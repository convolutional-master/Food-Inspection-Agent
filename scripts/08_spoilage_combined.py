"""Does the second look reduce errors? Join the mask results with the planner's yes/no answers.

    python scripts/08_spoilage_combined.py --split dev
    python scripts/08_spoilage_combined.py --split test

Needs results/spoilage_<split>.json (scripts/05) and results/second_opinion_<split>.json
(scripts/06). Writes results/spoilage_combined_<split>.json with, per group and overall, how many
spoiled photos were flagged and how many clean photos were flagged by mistake, for: the outlined
masks alone, the second look alone, either one, and both together.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from food_agent import config  # noqa: E402

WAYS = {"masks": lambda r: r["mask"], "second_look": lambda r: r["look"],
        "either": lambda r: r["mask"] or r["look"], "both": lambda r: r["mask"] and r["look"]}


def rates(rows: list[dict]) -> dict:
    spoiled = [r for r in rows if r["truth"]]
    clean = [r for r in rows if not r["truth"]]
    out = {"n_spoiled": len(spoiled), "n_clean": len(clean)}
    for name, fn in WAYS.items():
        out[name] = {"found": sum(fn(r) for r in spoiled) / len(spoiled) if spoiled else None,
                     "false_alarm": sum(fn(r) for r in clean) / len(clean) if clean else None,
                     "errors": sum(not fn(r) for r in spoiled) + sum(fn(r) for r in clean)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    args = ap.parse_args()

    masks = json.loads((config.RESULTS / f"spoilage_{args.split}.json").read_text(encoding="utf-8"))
    looks = json.loads((config.RESULTS / f"second_opinion_{args.split}.json").read_text(encoding="utf-8"))
    look_by_id = {(r["kind"], str(r["id"])): r for r in looks["rows"]}
    rows = []
    for m in masks["rows"]:
        look = look_by_id.get((m["kind"], str(m["id"])))
        if look is None:
            continue
        rows.append({"kind": m["kind"], "group": m["group"], "truth": m["truth_spoiled"],
                     "mask": bool(m["flagged"]), "look": bool(look["says_spoiled"])})
    if len(rows) != len(masks["rows"]):
        print(f"warning: {len(masks['rows']) - len(rows)} photos have no second-look answer")

    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    names = {"goldendot": "apple halves", "lemon": "lemons", "fruit": "whole fruit"}
    out = {"split": args.split, "n": len(rows), "outline_flag_at": masks["flag_at"],
           "rule_used": config.SPOILAGE_FLAG_RULE, "overall": rates(rows),
           "kinds": {names[k]: rates([r for r in rows if r["kind"] == k]) for k in names},
           "groups": {g: rates(rs) for g, rs in sorted(groups.items())}}
    path = config.RESULTS / f"spoilage_combined_{args.split}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")

    def f(v):
        return "  -  " if v is None else f"{v:5.0%}"
    print(f"{'':28} {'masks':>13} {'second look':>13} {'either':>13} {'both':>13}")
    print(f"{'':28} " + " ".join(f"{'found':>6} {'false':>6}" for _ in WAYS))
    for name, t in [*out["groups"].items(), *out["kinds"].items(), ("ALL", out["overall"])]:
        print(f"{name:28} " + " ".join(f"{f(t[w]['found']):>6} {f(t[w]['false_alarm']):>6}" for w in WAYS))
    o = out["overall"]
    print("errors (missed spoiled + false alarms): " + ", ".join(f"{w} {o[w]['errors']}" for w in WAYS))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
