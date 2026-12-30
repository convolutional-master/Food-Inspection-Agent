"""Step 2: date baselines on the fixed 50 full test photos.

  llava_full      LLaVA + adapter on the whole photo                 (the plan's baseline 1)
  fixed_pipeline  PP-OCRv5 finds text, a rule picks the date box,
                  crop, LLaVA reads the crop                         (the plan's baseline 2)
Extra rows, for context:
  ocr_only        PP-OCRv5's own text for the box the rule picked
  qwen_full       Qwen3-VL (the planner) on the whole photo, no tools
  llava_true_crop LLaVA on a crop around the TRUE date box: the ceiling for any crop method

Run with the vlm-env python from the project root:  python scripts/02_date_baselines.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from food_agent import config  # noqa: E402
from food_agent.date_pipeline import OCR_CACHE, cached_find_text, run_fixed_pipeline  # noqa: E402
from food_agent.dates import parse_printed_date  # noqa: E402
from food_agent.evalset import date_sample, load_test_photos  # noqa: E402
from food_agent.image_ops import load_image  # noqa: E402
from food_agent.llava_reader import LlavaDateReader  # noqa: E402
from food_agent.ocr import OcrEngine  # noqa: E402
from food_agent.ollama_client import OllamaClient, image_to_b64  # noqa: E402
from food_agent.scoring import score, summarize  # noqa: E402

METHODS = ["llava_full", "fixed_pipeline", "ocr_only", "qwen_full", "llava_true_crop"]


def inside(box, target) -> bool:
    """Does the chosen text box sit on the labelled date? (its centre is inside the label box)"""
    if box is None:
        return False
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return target[0] <= cx <= target[2] and target[1] <= cy <= target[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="run on all 665 test photos, not the 50")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    photos = load_test_photos() if args.all else date_sample()
    out_path = Path(args.out) if args.out else config.RESULTS / (
        "date_baselines_all.json" if args.all else "date_baselines.json")
    ref = config.EVAL_REFERENCE
    print(f"{len(photos)} photos")

    reader = LlavaDateReader()
    qwen = OllamaClient()
    rows = []
    t_start = time.time()
    with OcrEngine() as ocr:
        for n, p in enumerate(photos, 1):
            full = load_image(p["full"]["image"])
            answer = p["answer"]
            row = {"source": p["source"], "answer": answer, "size": list(full.size), "pred": {}, "sec": {}}

            t0 = time.time()
            row["pred"]["llava_full"] = reader.read_one(full)
            row["sec"]["llava_full"] = time.time() - t0

            boxes, ocr_ms = cached_find_text(ocr, p["full"]["image"], OCR_CACHE)
            t0 = time.time()
            res = run_fixed_pipeline(full, boxes, reader, ocr_ms, ref)
            row["pred"]["fixed_pipeline"] = res.pred
            row["sec"]["fixed_pipeline"] = time.time() - t0 + ocr_ms / 1000
            row["pipeline"] = {"source": res.source, "box": res.box, "crop_box": res.crop_box,
                               "ocr_text": res.ocr_text, "n_boxes": res.n_boxes,
                               "box_on_label": inside(res.box, p["full"]["date_bbox"])}

            # OCR's own reading of the chosen box, trimmed to the part that parses as a date.
            matched = parse_printed_date(res.ocr_text, ref).matched if res.ocr_text else ""
            row["pred"]["ocr_only"] = matched or res.ocr_text
            row["sec"]["ocr_only"] = ocr_ms / 1000

            t0 = time.time()
            reply = qwen.chat([{"role": "user", "content": config.LLAVA_QUESTION,
                                "images": [image_to_b64(full, max_side=1280)]}], num_predict=32)
            row["pred"]["qwen_full"] = reply.content
            row["sec"]["qwen_full"] = time.time() - t0

            t0 = time.time()
            row["pred"]["llava_true_crop"] = reader.read_one(load_image(p["crop"]["image"]))
            row["sec"]["llava_true_crop"] = time.time() - t0

            row["score"] = {m: score(row["pred"][m], answer, ref) for m in METHODS}
            rows.append(row)
            marks = " ".join(f"{m}={'Y' if row['score'][m]['exact'] else 'n'}" for m in METHODS)
            print(f"[{n:3d}/{len(photos)}] {p['source']} {answer!r:14} {marks}", flush=True)

    summary = {m: summarize([r["score"][m] for r in rows]) for m in METHODS}
    for m in METHODS:
        summary[m]["sec_per_photo"] = sum(r["sec"][m] for r in rows) / len(rows)
    found = [r for r in rows if r["pipeline"]["source"] == "crop"]
    summary["fixed_pipeline"]["date_box_found"] = len(found) / len(rows)
    summary["fixed_pipeline"]["date_box_on_label"] = sum(r["pipeline"]["box_on_label"] for r in rows) / len(rows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"n": len(rows), "reference_date": ref.isoformat(),
                                    "summary": summary, "rows": rows}, indent=1, ensure_ascii=False),
                        encoding="utf-8")

    print(f"\n{'method':18} {'exact':>6} {'digits':>7} {'same date':>10} {'CER':>6} {'s/photo':>8}")
    for m in METHODS:
        s = summary[m]
        print(f"{m:18} {s['exact']:6.3f} {s['digits']:7.3f} {s['same_date']:10.3f} {s['cer']:6.3f} "
              f"{s['sec_per_photo']:8.2f}")
    fp = summary["fixed_pipeline"]
    print(f"\nfixed pipeline: a date box was found on {fp['date_box_found']:.0%} of photos; "
          f"it was on the labelled date on {fp['date_box_on_label']:.0%}")
    print(f"total {time.time() - t_start:.0f} s, wrote {out_path}")
    reader.unload()


if __name__ == "__main__":
    main()
