"""Measure the planner's yes/no opinion on visible spoilage.

    python scripts/06_second_opinion.py --split dev
    python scripts/06_second_opinion.py --split test     # once, for the numbers to report

Writes results/second_opinion_<split>.json: for every photo the true label and the answer, plus
found and false-alarm rates per group.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from food_agent import config  # noqa: E402
from food_agent.ollama_client import OllamaClient  # noqa: E402
from food_agent.second_opinion import ask  # noqa: E402
from food_agent.spoilage_data import load_item, load_sets  # noqa: E402


def group_of(item: dict) -> str:
    if item["kind"] == "goldendot":
        return f"apple halves, day-step {item['landmark']:02d}"
    if item["kind"] == "lemon":
        return f"lemon, {item['group']}"
    return f"whole fruit, {'rotten' if item['spoiled'] else 'fresh'}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    items = load_sets()[args.split]
    if args.limit:
        items = items[:: max(1, len(items) // args.limit)]
    planner = OllamaClient()
    rows, t0 = [], time.time()
    for n, item in enumerate(items, 1):
        data = load_item(item)
        op = ask(planner, data["image"])
        rows.append({"kind": item["kind"], "id": item["id"], "group": group_of(item),
                     "truth_spoiled": data["spoiled"], "says_spoiled": op.spoilage_visible, "what": op.what,
                     "seconds": op.seconds})
        if n % 25 == 0 or n == len(items):
            print(f"  {n}/{len(items)}  {time.time() - t0:.0f} s", flush=True)

    def rate(rs, want):
        rs = [r for r in rs if r["truth_spoiled"] == want]
        return sum(bool(r["says_spoiled"]) for r in rs) / len(rs) if rs else None

    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    table = {g: {"n": len(rs), "found": rate(rs, True), "false_alarm": rate(rs, False)}
             for g, rs in sorted(groups.items())}
    overall = {k: {"n": sum(r["kind"] == k for r in rows),
                   "found": rate([r for r in rows if r["kind"] == k], True),
                   "false_alarm": rate([r for r in rows if r["kind"] == k], False)}
               for k in ("goldendot", "lemon", "fruit")}
    overall["all"] = {"n": len(rows), "found": rate(rows, True), "false_alarm": rate(rows, False),
                      "no_answer": sum(r["says_spoiled"] is None for r in rows),
                      "sec_per_photo": sum(r["seconds"] for r in rows) / max(len(rows), 1)}
    out = config.RESULTS / f"second_opinion_{args.split}.json"
    out.write_text(json.dumps({"split": args.split, "model": config.QWEN_TAG, "overall": overall,
                               "groups": table, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")

    def f(v):
        return "   -  " if v is None else f"{v:6.0%}"
    print(f"\n{'group':30} {'n':>4} {'found':>6} {'false alarm':>12}")
    for g, t in table.items():
        print(f"{g:30} {t['n']:4d} {f(t['found'])} {f(t['false_alarm']):>12}")
    for k, t in overall.items():
        print(f"{k:30} {t['n']:4d} {f(t['found'])} {f(t['false_alarm']):>12}")
    print(f"total {time.time() - t0:.0f} s, wrote {out}")


if __name__ == "__main__":
    main()
