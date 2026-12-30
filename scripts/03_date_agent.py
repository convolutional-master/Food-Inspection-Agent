"""Step 3: run the date agent on the same 50 photos as the baselines, and compare.

Saves one trace per photo under results/traces/date_agent/, and results/date_agent.json.
Run with the vlm-env python from the project root:  python scripts/03_date_agent.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from food_agent import config  # noqa: E402
from food_agent.date_agent import DateAgent  # noqa: E402
from food_agent.date_pipeline import OCR_CACHE, cached_find_text  # noqa: E402
from food_agent.evalset import date_sample, fresh_sample, load_test_photos  # noqa: E402
from food_agent.image_ops import load_image  # noqa: E402
from food_agent.llava_reader import LlavaDateReader  # noqa: E402
from food_agent.ocr import OcrEngine  # noqa: E402
from food_agent.ollama_client import OllamaClient  # noqa: E402
from food_agent.scoring import score, summarize  # noqa: E402


def centre_inside(box, target) -> bool:
    if box is None:
        return False
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return target[0] <= cx <= target[2] and target[1] <= cy <= target[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="run on all 665 test photos, not the 50")
    ap.add_argument("--fresh", type=int, default=0,
                    help="run on N test photos outside the 50 (never looked at while building)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N photos (for a quick check)")
    ap.add_argument("--tag", default="date_agent", help="name for the results file and trace folder")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--images", action="store_true", help="also save the view after each step")
    args = ap.parse_args()

    photos = load_test_photos() if args.all else fresh_sample(args.fresh) if args.fresh else date_sample()
    if args.limit:
        photos = photos[:args.limit]
    if args.fresh and args.tag == "date_agent":
        args.tag = "date_agent_fresh"
    ref = config.EVAL_REFERENCE
    trace_dir = config.TRACES / args.tag
    out_path = config.RESULTS / f"{args.tag}.json"
    print(f"{len(photos)} photos, traces -> {trace_dir}")

    reader = LlavaDateReader()
    planner = OllamaClient()
    rows = []
    t_start = time.time()
    with OcrEngine() as ocr:
        agent = DateAgent(planner, ocr, reader, max_steps=args.max_steps, reference=ref)
        for n, p in enumerate(photos, 1):
            image = load_image(p["full"]["image"])
            first_boxes, ocr_ms = cached_find_text(ocr, p["full"]["image"], OCR_CACHE)
            stem = Path(p["source"]).stem
            res = agent.run(image, first_boxes,
                            save_dir=(trace_dir / stem) if args.images else None)
            s = score(res.answer, p["answer"], ref)
            row = {"source": p["source"], "answer": p["answer"], "pred": res.answer, "score": s,
                   "ended": res.ended, "first_look": res.first_look,
                   "first_look_score": score(res.first_look, p["answer"], ref),
                   "n_steps": DateAgent._tool_steps(res),
                   "confident": res.confident,
                   "support": res.support, "tools": [st["tool"] for st in res.steps],
                   "readings": res.readings, "ocr_dates": res.ocr_dates,
                   "date_box": res.date_box,
                   "box_on_label": centre_inside(res.date_box, p["full"]["date_bbox"]),
                   "seconds": res.seconds + ocr_ms / 1000, "planner_tokens": res.planner_tokens}
            rows.append(row)
            DateAgent.save_trace(res, trace_dir / f"{stem}.json",
                                 {"source": p["source"], "label": p["answer"], "score": s})
            print(f"[{n:3d}/{len(photos)}] {p['source']} {p['answer']!r:14} -> {res.answer!r:14} "
                  f"{'Y' if s['exact'] else 'n'} look={res.first_look!r} {res.ended} "
                  f"{' > '.join(row['tools'])}", flush=True)

    summary = summarize([r["score"] for r in rows])
    summary["sec_per_photo"] = sum(r["seconds"] for r in rows) / len(rows)
    summary["mean_steps"] = sum(r["n_steps"] for r in rows) / len(rows)
    summary["ended"] = dict(Counter(r["ended"] for r in rows))
    summary["date_box_on_label"] = sum(r["box_on_label"] for r in rows) / len(rows)
    conf = [r for r in rows if r["confident"]]
    summary["confident_share"] = len(conf) / len(rows)
    summary["exact_when_confident"] = (sum(r["score"]["exact"] for r in conf) / len(conf)) if conf else None
    summary["same_date_when_confident"] = (sum(r["score"]["same_date"] for r in conf) / len(conf)) if conf else None
    summary["tool_calls"] = dict(Counter(t for r in rows for t in r["tools"]))

    # The planner's first look is Qwen3-VL alone on the whole photo: a baseline from the same run.
    baselines = {"qwen_first_look": summarize([r["first_look_score"] for r in rows])}
    out_path.write_text(json.dumps({"n": len(rows), "max_steps": args.max_steps,
                                    "reference_date": ref.isoformat(), "summary": summary,
                                    "baselines": baselines, "rows": rows},
                                   indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'method':18} {'exact':>6} {'digits':>7} {'same date':>10} {'CER':>6} {'s/photo':>8}")
    base_file = config.RESULTS / ("date_baselines_all.json" if args.all else "date_baselines.json")
    if base_file.exists() and not args.limit:
        base = json.loads(base_file.read_text(encoding="utf-8"))
        if {r["source"] for r in base["rows"]} == {r["source"] for r in rows}:
            for m, s in base["summary"].items():
                print(f"{m:18} {s['exact']:6.3f} {s['digits']:7.3f} {s['same_date']:10.3f} {s['cer']:6.3f} "
                      f"{s['sec_per_photo']:8.2f}")
    b = baselines["qwen_first_look"]
    print(f"{'qwen_first_look':18} {b['exact']:6.3f} {b['digits']:7.3f} {b['same_date']:10.3f} {b['cer']:6.3f}")
    print(f"{args.tag:18} {summary['exact']:6.3f} {summary['digits']:7.3f} {summary['same_date']:10.3f} "
          f"{summary['cer']:6.3f} {summary['sec_per_photo']:8.2f}")
    print(f"\nsteps per photo: {summary['mean_steps']:.1f}   ended: {summary['ended']}")
    print(f"tool calls: {summary['tool_calls']}")
    print(f"date box on the labelled date: {summary['date_box_on_label']:.0%}")
    if conf:
        print(f"marked confident: {summary['confident_share']:.0%} of photos, "
              f"exact on those: {summary['exact_when_confident']:.3f}, "
              f"same date on those: {summary['same_date_when_confident']:.3f}")
    print(f"total {time.time() - t_start:.0f} s, wrote {out_path}")
    reader.unload()


if __name__ == "__main__":
    main()
