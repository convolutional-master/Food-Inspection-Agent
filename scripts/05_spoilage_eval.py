"""Steps 4-5: score zero-shot spoilage masks (Grounding DINO boxes -> SAM masks).

Use --split dev while choosing settings, and --split test once for the numbers to report.
Run with the vlm-env python from the project root, for example:

    python scripts/05_spoilage_eval.py --split dev --device cuda --tag dev_default
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from food_agent import config  # noqa: E402
from food_agent.render import GREEN, outline, shade  # noqa: E402
from food_agent.spoilage import SpoilageDetector, SpoilageSettings, mask_iou  # noqa: E402
from food_agent.spoilage_data import load_item, load_sets  # noqa: E402


def mean(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else None


def group_of(item: dict) -> str:
    if item["kind"] == "goldendot":
        return f"apple halves, day-step {item['landmark']:02d}"
    if item["kind"] == "lemon":
        return f"lemon, {item['group']}"
    return f"whole fruit, {'rotten' if item['spoiled'] else 'fresh'}"


def main() -> None:
    d = SpoilageSettings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--limit", type=int, default=0, help="at most N items per kind")
    ap.add_argument("--kinds", default="goldendot,lemon,fruit")
    ap.add_argument("--overlays", type=int, default=0, help="save this many marked-up photos per group")
    ap.add_argument("--flag-at", type=float, default=config.SPOILAGE_FLAG_AT,
                    help="outlined share that counts as 'spoilage seen'")
    ap.add_argument("--food-prompt", default=d.food_prompt)
    ap.add_argument("--spoil-prompt", default=d.spoil_prompt)
    ap.add_argument("--food-threshold", type=float, default=d.food_threshold)
    ap.add_argument("--spoil-threshold", type=float, default=d.spoil_threshold)
    ap.add_argument("--max-box-share", type=float, default=d.max_box_share_of_food)
    args = ap.parse_args()

    settings = SpoilageSettings(food_prompt=args.food_prompt, spoil_prompt=args.spoil_prompt,
                                food_threshold=args.food_threshold, spoil_threshold=args.spoil_threshold,
                                max_box_share_of_food=args.max_box_share)
    tag = args.tag or args.split
    kinds = set(args.kinds.split(","))
    items = [i for i in load_sets()[args.split] if i["kind"] in kinds]
    if args.limit:
        seen, kept = defaultdict(int), []
        for it in items:
            if seen[group_of(it)] < args.limit:
                seen[group_of(it)] += 1
                kept.append(it)
        items = kept
    print(f"{len(items)} items from the {args.split} set; settings: {settings}")

    detector = SpoilageDetector(args.device)
    overlay_dir = config.RESULTS / "spoilage_overlays" / tag
    saved = defaultdict(int)
    rows = []
    t_start = time.time()
    for n, item in enumerate(items, 1):
        data = load_item(item)
        res = detector.analyse(data["image"], settings)
        pred = res.spoil_mask if res.spoil_mask is not None else np.zeros(data["image"].size[::-1], bool)
        row = {"kind": item["kind"], "id": item["id"], "group": group_of(item),
               "truth_spoiled": data["spoiled"], "food_found": res.food_found,
               "pred_share": res.spoiled_fraction, "flagged": res.spoiled_fraction >= args.flag_at,
               "boxes_kept": len(res.spoil_boxes), "boxes_dropped": len(res.dropped_boxes),
               "seconds": res.seconds}
        if data["spoil_mask"] is not None:
            row["truth_px"] = int(data["spoil_mask"].sum())
            row["iou"] = mask_iou(pred, data["spoil_mask"])
        if data["food_mask"] is not None:
            food_px = int(data["food_mask"].sum())
            row["truth_share"] = row["truth_px"] / food_px if food_px else 0.0
            row["food_iou"] = mask_iou(res.food_mask, data["food_mask"]) if res.food_mask is not None else 0.0
        rows.append(row)

        g = row["group"]
        if saved[g] < args.overlays:
            saved[g] += 1
            overlay_dir.mkdir(parents=True, exist_ok=True)
            pic = data["image"]
            if res.food_mask is not None:
                pic = outline(pic, res.food_mask, GREEN)
            pic = shade(pic, pred)
            if data["spoil_mask"] is not None:
                pic = outline(pic, data["spoil_mask"], (255, 255, 255))      # white line = ground truth
            name = f"{g.replace(',', '').replace(' ', '_')}__{Path(str(item['id'])).stem}.jpg"
            pic.thumbnail((900, 900))
            pic.save(overlay_dir / name, quality=85)
        if n % 20 == 0 or n == len(items):
            print(f"  {n}/{len(items)}  {time.time() - t_start:.0f} s", flush=True)

    # ---- summary per group ---------------------------------------------------------------
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    table = {}
    for g in sorted(groups):
        rs = groups[g]
        spoiled = [r for r in rs if r["truth_spoiled"]]
        clean = [r for r in rs if not r["truth_spoiled"]]
        table[g] = {
            "n": len(rs), "n_spoiled": len(spoiled), "n_clean": len(clean),
            "iou": mean(r["iou"] for r in spoiled if "iou" in r),
            "found": mean(r["flagged"] for r in spoiled),
            "false_alarm": mean(r["flagged"] for r in clean),
            "share_error": mean(abs(r["pred_share"] - r["truth_share"]) for r in rs if "truth_share" in r),
            "food_iou": mean(r["food_iou"] for r in rs if "food_iou" in r),
            "no_food_found": mean(not r["food_found"] for r in rs),
        }

    def pool(kind):
        rs = [r for r in rows if r["kind"] == kind]
        spoiled = [r for r in rs if r["truth_spoiled"]]
        clean = [r for r in rs if not r["truth_spoiled"]]
        return {"n": len(rs), "iou": mean(r["iou"] for r in spoiled if "iou" in r),
                "found": mean(r["flagged"] for r in spoiled), "false_alarm": mean(r["flagged"] for r in clean)}
    overall = {k: pool(k) for k in sorted(kinds) if any(r["kind"] == k for r in rows)}
    masked = [r for r in rows if r["truth_spoiled"] and "iou" in r]
    overall["all_with_masks"] = {"n": len(masked), "iou": mean(r["iou"] for r in masked)}
    overall["all"] = {"n": len(rows), "found": mean(r["flagged"] for r in rows if r["truth_spoiled"]),
                      "false_alarm": mean(r["flagged"] for r in rows if not r["truth_spoiled"]),
                      "sec_per_photo": mean(r["seconds"] for r in rows)}

    out = config.RESULTS / f"spoilage_{tag}.json"
    out.write_text(json.dumps({"split": args.split, "device": args.device, "flag_at": args.flag_at,
                               "settings": settings.__dict__, "overall": overall, "groups": table,
                               "rows": rows}, indent=1), encoding="utf-8")

    def f(v, pct=False):
        if v is None:
            return "   -  "
        return f"{v:6.0%}" if pct else f"{v:6.3f}"
    print(f"\n{'group':30} {'n':>4} {'IoU':>6} {'found':>6} {'false':>6} {'share':>6} {'food':>6}")
    print(f"{'':30} {'':>4} {'':>6} {'':>6} {'alarm':>6} {'error':>6} {'IoU':>6}")
    for g, t in table.items():
        print(f"{g:30} {t['n']:4d} {f(t['iou'])} {f(t['found'], True)} {f(t['false_alarm'], True)} "
              f"{f(t['share_error'])} {f(t['food_iou'])}")
    print()
    for k, t in overall.items():
        print(f"{k:16} " + "  ".join(f"{name}={f(v, name in ('found', 'false_alarm')).strip()}"
                                      for name, v in t.items() if name != "n") + f"  (n={t['n']})")
    print(f"\ntotal {time.time() - t_start:.0f} s, wrote {out}")


if __name__ == "__main__":
    main()
