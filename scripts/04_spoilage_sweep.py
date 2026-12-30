"""Step 5, choosing settings: try prompts, thresholds and box filters on the DEV set only.

Each prompt is run once per photo at a low threshold; thresholds and filters are then applied to
the saved boxes and masks, so the whole grid costs little more than one pass.

    python scripts/04_spoilage_sweep.py --device cuda

Writes results/spoilage_sweep.json (one row per setting) and prints the best few. The test set is
not touched here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from food_agent import config  # noqa: E402
from food_agent.spoilage import SpoilageDetector, SpoilageSettings, _box_inter, mask_iou  # noqa: E402
from food_agent.spoilage_data import load_item, load_sets  # noqa: E402

PROMPTS = [
    "mold. rotten spot.",
    "mold.",
    "rotten spot.",
    "mold. rot. bruise.",
    "dark spot. mold.",
    "white mold. black mold. brown rot.",
    "spoiled area.",
    "fungus. decay.",
    "brown spot. black spot. white fuzz.",
]
THRESHOLDS = [0.18, 0.22, 0.26, 0.30, 0.35, 0.40]
MAX_SHARES = [0.35, 0.50, 0.70, 0.85, 1.01]          # 1.01 keeps boxes that cover the whole food
FLAG_AT = [0.005, 0.01, 0.02, 0.05]
LOW = 0.15
MAX_BOXES = 16


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    base = SpoilageSettings()
    items = load_sets()["dev"]
    if args.limit:
        items = items[:: max(1, len(items) // args.limit)]
    print(f"{len(items)} dev items, {len(PROMPTS)} prompts", flush=True)
    detector = SpoilageDetector(args.device)

    # stats[(prompt, thr, share)] = list of per-item dicts
    stats = defaultdict(list)
    t0 = time.time()
    for n, item in enumerate(items, 1):
        data = load_item(item)
        original = data["image"]
        scale = min(1.0, base.max_side / max(original.size))
        work = original if scale == 1.0 else original.resize(
            (round(original.width * scale), round(original.height * scale)), Image.LANCZOS)
        truth = data["spoil_mask"]
        if truth is not None and scale != 1.0:
            truth = np.asarray(Image.fromarray(truth).resize(work.size, Image.NEAREST))
        kind = item["kind"]
        meta = {"kind": kind, "spoiled": data["spoiled"], "has_mask": truth is not None}

        food = detector.detect(work, base.food_prompt, base.food_threshold, base.text_threshold)[:6]
        emb = detector.embed(work) if food else None
        food_mask = detector.masks(emb, [d.box for d in food]).any(axis=0) if food else None
        if food_mask is None or not food_mask.any():
            for key in [(p, t, s) for p in PROMPTS for t in THRESHOLDS for s in MAX_SHARES]:
                stats[key].append({**meta, "share": 0.0, "iou": mask_iou(np.zeros_like(truth), truth)
                                   if truth is not None else None, "no_food": True})
            continue
        ys, xs = np.nonzero(food_mask)
        food_box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        food_box_area = (food_box[2] - food_box[0]) * (food_box[3] - food_box[1])
        food_px = food_mask.sum()

        for prompt in PROMPTS:
            dets = [d for d in detector.detect(work, prompt, LOW, base.text_threshold)
                    if d.area > 0 and _box_inter(d.box, food_box) / d.area >= base.min_box_on_food][:MAX_BOXES]
            masks = detector.masks(emb, [d.box for d in dets]) & food_mask if dets else None
            shares = [d.area / food_box_area for d in dets]
            for thr in THRESHOLDS:
                for max_share in MAX_SHARES:
                    keep = [i for i, d in enumerate(dets) if d.score >= thr and shares[i] <= max_share]
                    pred = masks[keep].any(axis=0) if keep else np.zeros_like(food_mask)
                    stats[(prompt, thr, max_share)].append({
                        **meta, "share": float(pred.sum() / food_px),
                        "iou": mask_iou(pred, truth) if truth is not None else None})
        if n % 20 == 0 or n == len(items):
            print(f"  {n}/{len(items)}  {time.time() - t0:.0f} s", flush=True)

    def mean(xs):
        xs = list(xs)
        return float(np.mean(xs)) if xs else None

    rows = []
    for (prompt, thr, max_share), rs in stats.items():
        masked = [r for r in rs if r["spoiled"] and r["has_mask"]]
        row = {"prompt": prompt, "threshold": thr, "max_box_share": max_share,
               "iou": mean(r["iou"] for r in masked),
               "iou_goldendot": mean(r["iou"] for r in masked if r["kind"] == "goldendot"),
               "iou_lemon": mean(r["iou"] for r in masked if r["kind"] == "lemon"), "flag": {}}
        for f in FLAG_AT:
            found = mean(r["share"] >= f for r in rs if r["spoiled"])
            false = mean(r["share"] >= f for r in rs if not r["spoiled"])
            per_kind = {k: {"found": mean(r["share"] >= f for r in rs if r["spoiled"] and r["kind"] == k),
                            "false_alarm": mean(r["share"] >= f for r in rs if not r["spoiled"] and r["kind"] == k)}
                        for k in ("goldendot", "lemon", "fruit")}
            row["flag"][str(f)] = {"found": found, "false_alarm": false, "balanced": (found + 1 - false) / 2,
                                   "per_kind": per_kind}
        rows.append(row)

    out = config.RESULTS / "spoilage_sweep.json"
    out.write_text(json.dumps({"n_items": len(items), "low_threshold": LOW, "rows": rows}, indent=1),
                   encoding="utf-8")

    print("\nBest by mask IoU:")
    for r in sorted(rows, key=lambda r: -r["iou"])[:8]:
        f = r["flag"]["0.01"]
        print(f"  IoU {r['iou']:.3f} (apple {r['iou_goldendot']:.3f}, lemon {r['iou_lemon']:.3f})  "
              f"found {f['found']:.0%} false {f['false_alarm']:.0%}  thr {r['threshold']} share<={r['max_box_share']} "
              f"{r['prompt']!r}")
    print("\nBest by flagging (found and false alarms balanced), any flag level:")
    flat = [(r["flag"][k]["balanced"], k, r) for r in rows for k in r["flag"]]
    for bal, k, r in sorted(flat, key=lambda x: -x[0])[:8]:
        f = r["flag"][k]
        print(f"  balanced {bal:.3f} found {f['found']:.0%} false {f['false_alarm']:.0%} flag_at {k}  IoU {r['iou']:.3f}  "
              f"thr {r['threshold']} share<={r['max_box_share']} {r['prompt']!r}")
    print(f"\ntotal {time.time() - t0:.0f} s, wrote {out}")


if __name__ == "__main__":
    main()
