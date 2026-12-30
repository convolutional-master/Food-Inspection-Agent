"""Step 7: does a second model (InternVL3.5-4B) reduce errors? Measured offline.

The challenger needs about 9.5 GB of GPU memory, so stop the app and unload Qwen3-VL first.

    python scripts/09_challenger.py --part spoilage --split dev    # same yes/no question as the planner
    python scripts/09_challenger.py --part dates                   # reads the date on the fixed 50 photos
    python scripts/09_challenger.py --part dates --fresh           # the same on the 100 further photos
    python scripts/09_challenger.py --part report                  # no GPU: combine with the other results

--part report writes results/challenger_report.json and prints the comparison.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from food_agent import config  # noqa: E402
from food_agent.scoring import same_date, score, summarize  # noqa: E402


def yes_no(text: str) -> bool | None:
    try:
        return bool(json.loads(text[text.index("{"): text.rindex("}") + 1])["spoilage_visible"])
    except Exception:
        pass
    m = re.search(r"\b(true|false|yes|no)\b", text.lower())
    return None if m is None else m.group(1) in ("true", "yes")


def run_spoilage(split: str) -> None:
    from food_agent.challenger import Challenger
    from food_agent.second_opinion import QUESTION
    from food_agent.spoilage_data import item_path, load_sets
    items = load_sets()[split]
    rows, t0 = [], time.time()
    with Challenger() as ch:
        for n, item in enumerate(items, 1):
            text, secs = ch.ask(item_path(item), QUESTION, max_new_tokens=60)
            # The true label is taken from the planner's result file in the report step.
            rows.append({"kind": item["kind"], "id": item["id"],
                         "says_spoiled": yes_no(text), "text": text[:200], "seconds": secs})
            if n % 25 == 0 or n == len(items):
                print(f"  {n}/{len(items)}  {time.time() - t0:.0f} s", flush=True)
    out = config.RESULTS / f"challenger_spoilage_{split}.json"
    out.write_text(json.dumps({"split": split, "model": "InternVL3.5-4B", "rows": rows}, indent=1,
                              ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")


def run_dates(fresh: bool = False) -> None:
    from food_agent.challenger import Challenger
    from food_agent.evalset import date_sample, fresh_sample
    ref = config.EVAL_REFERENCE
    photos = fresh_sample(100) if fresh else date_sample()
    rows, t0 = [], time.time()
    with Challenger() as ch:
        for n, p in enumerate(photos, 1):
            text, secs = ch.ask(p["full"]["image"], config.LLAVA_QUESTION, max_new_tokens=24)
            rows.append({"source": p["source"], "answer": p["answer"], "pred": text,
                         "score": score(text, p["answer"], ref), "seconds": secs})
            if n % 10 == 0:
                print(f"  {n}/{len(photos)}  {time.time() - t0:.0f} s", flush=True)
    out = config.RESULTS / ("challenger_dates_fresh.json" if fresh else "challenger_dates.json")
    out.write_text(json.dumps({"model": "InternVL3.5-4B", "summary": summarize([r["score"] for r in rows]),
                               "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")


def load(name: str):
    path = config.RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def report() -> None:
    out: dict = {"model": "InternVL3.5-4B"}

    # ---- spoilage: planner's yes/no alone, challenger alone, and the two together ----------
    for split in ("dev", "test"):
        planner, chall = load(f"second_opinion_{split}.json"), load(f"challenger_spoilage_{split}.json")
        if not (planner and chall):
            continue
        c_by = {(r["kind"], str(r["id"])): r for r in chall["rows"]}
        rows = [(r["truth_spoiled"], bool(r["says_spoiled"]), bool(c_by[(r["kind"], str(r["id"]))]["says_spoiled"]))
                for r in planner["rows"] if (r["kind"], str(r["id"])) in c_by]
        ways = {"planner alone": lambda p, c: p, "challenger alone": lambda p, c: c,
                "either says yes": lambda p, c: p or c, "both say yes": lambda p, c: p and c}
        table = {}
        for name, fn in ways.items():
            missed = sum(t and not fn(p, c) for t, p, c in rows)
            false = sum((not t) and fn(p, c) for t, p, c in rows)
            n_sp, n_cl = sum(t for t, _, _ in rows), sum(not t for t, _, _ in rows)
            table[name] = {"found": 1 - missed / n_sp, "false_alarm": false / n_cl, "errors": missed + false}
        out[f"spoilage_{split}"] = {"n": len(rows), "ways": table}
        print(f"\nSpoilage, {split} photos (n={len(rows)}): spoiled found / clean flagged / errors")
        for name, t in table.items():
            print(f"  {name:18} {t['found']:5.0%}  {t['false_alarm']:5.0%}  {t['errors']:3d}")

    # ---- dates: can the challenger confirm more readings, or catch wrong ones? -------------
    for key, agent_file, chall_file in (("dates", "date_agent.json", "challenger_dates.json"),
                                        ("dates_fresh", "date_agent_fresh.json", "challenger_dates_fresh.json")):
        agent, chall = load(agent_file), load(chall_file)
        if not (agent and chall):
            continue
        ref = config.EVAL_REFERENCE
        c_by = {r["source"]: r for r in chall["rows"]}
        rows = [(r, c_by[r["source"]]) for r in agent["rows"] if r["source"] in c_by]

        def tally(confirmed_fn):
            conf = [(r, c) for r, c in rows if confirmed_fn(r, c)]
            return {"confirmed_share": len(conf) / len(rows),
                    "confirmed_and_wrong": sum(not r["score"]["same_date"] for r, _ in conf),
                    "sent_to_a_person": len(rows) - len(conf)}

        def agrees(r, c):
            return bool(r["pred"]) and same_date(c["pred"], r["pred"], ref)

        def n_sources(r):
            s = r["support"]
            return s["first_look_agrees"] + s["reader_agrees"] + s["ocr_agrees"]

        ways = {
            "agent as built (2 of 3 sources)": lambda r, c: r["confident"],
            "challenger as a fourth source (2 of 4)":
                lambda r, c: r["support"]["parses_as_date"] and n_sources(r) + agrees(r, c) >= 2,
            "challenger must also agree (veto)": lambda r, c: r["confident"] and agrees(r, c),
        }
        table = {name: tally(fn) for name, fn in ways.items()}
        out[key] = {"n": len(rows), "challenger_alone": chall["summary"],
                        "agent_same_date": sum(r["score"]["same_date"] for r, _ in rows) / len(rows),
                        "ways": table}
        print(f"\nDates ({key}), {len(rows)} photos. Challenger alone: exact {chall['summary']['exact']:.2f}, "
              f"same date {chall['summary']['same_date']:.2f}")
        print("  rule                                     confirmed  confirmed but wrong  sent to a person")
        for name, t in table.items():
            print(f"  {name:40} {t['confirmed_share']:8.0%} {t['confirmed_and_wrong']:20d} {t['sent_to_a_person']:17d}")

    path = config.RESULTS / "challenger_report.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["spoilage", "dates", "report"], required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--fresh", action="store_true", help="dates: use the 100 further photos")
    args = ap.parse_args()
    if args.part == "spoilage":
        run_spoilage(args.split)
    elif args.part == "dates":
        run_dates(args.fresh)
    else:
        report()


if __name__ == "__main__":
    main()
