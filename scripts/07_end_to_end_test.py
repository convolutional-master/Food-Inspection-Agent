"""End-to-end test of the running app on real photos.

Start the app first (python server.py), then:

    python scripts/07_end_to_end_test.py            # all cases
    python scripts/07_end_to_end_test.py --limit 3  # a quick look

Each case is a real label photo (ExpDate test set), usually a real food photo (held-out part of
the spoilage sets) and a compare date. The case goes through the same HTTP API the web page
uses, so the upload, the queue, the models, the verdict and the saved report are all exercised.
The expected verdict is worked out from the true printed date and the true condition of the
food. Results go to results/end_to_end.json; every inspection is also saved by the app under
results/inspections/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from food_agent import config  # noqa: E402
from food_agent.samples import test_cases  # noqa: E402
from food_agent.scoring import same_date  # noqa: E402


def wait_ready(base: str, timeout: float = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            s = requests.get(f"{base}/api/status", timeout=5).json()
            if s["status"] == "ready":
                return
            if s["status"] == "error":
                raise SystemExit(f"The app could not load its models: {s['error']}")
        except requests.ConnectionError:
            pass
        time.sleep(3)
    raise SystemExit("The app did not become ready in time. Is server.py running?")


def run_case(base: str, case: dict, upload: bool) -> dict:
    """Run one case. ``upload`` sends the photo files, as a person would; otherwise by sample id."""
    t0 = time.time()
    if upload:
        files = {"label": (Path(case["label_path"]).name, Path(case["label_path"]).read_bytes(), "image/jpeg")}
        if case["food_path"]:
            files["food"] = (Path(case["food_path"]).name, Path(case["food_path"]).read_bytes(), "image/jpeg")
        resp = requests.post(f"{base}/api/inspect", files=files, data={"compare_with": case["compare_with"]},
                             timeout=60)
    else:
        # By sample id. The compare date is always sent: without it the app uses today's date.
        resp = requests.post(f"{base}/api/inspect", files={"sample": (None, case["id"]),
                                                           "compare_with": (None, case["compare_with"])}, timeout=60)
    resp.raise_for_status()
    job = resp.json()["job"]
    while True:
        time.sleep(1.0)
        j = requests.get(f"{base}/api/jobs/{job}", timeout=10).json()
        if j["status"] == "error":
            return {"error": j["error"], "seconds": time.time() - t0}
        if j["status"] == "done":
            record = requests.get(f"{base}/api/inspections/{j['inspection_id']}", timeout=10).json()
            record["wall_seconds"] = time.time() - t0
            return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8600")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(config.RESULTS / "end_to_end.json"))
    args = ap.parse_args()

    cases = test_cases()[: args.limit or None]
    wait_ready(args.base)
    print(f"{len(cases)} cases against {args.base}")

    rows = []
    for n, case in enumerate(cases, 1):
        # Alternate between the two ways in: real file uploads, and the page's "try a sample".
        upload = n % 2 == 1
        record = run_case(args.base, case, upload)
        if "error" in record:
            row = {**{k: case[k] for k in ("id", "title", "label_answer", "food_kind", "compare_with",
                                           "expected_verdict", "food_truth_spoiled")},
                   "via": "upload" if upload else "sample", "error": record["error"], "ok": False,
                   "verdict": "error", "date_read": None, "date_ok": False, "spoiled_share": None,
                   "spoilage_seen": None,
                   "spoilage_ok": None, "seconds": record["seconds"], "inspection_id": None}
        else:
            reference = date.fromisoformat(case["compare_with"])
            flagged = bool(record["spoilage_seen"])
            folder = config.RESULTS / "inspections" / record["id"]
            saved = all((folder / f).exists() for f in ["report.json", *record["files"].values()])
            row = {
                **{k: case[k] for k in ("id", "title", "label_answer", "food_kind", "compare_with",
                                        "expected_verdict", "food_truth_spoiled")},
                "via": "upload" if upload else "sample",
                "verdict": record["verdict"], "ok": record["verdict"] == case["expected_verdict"],
                "date_read": record["date_read"],
                "date_ok": bool(record["date_read"]) and same_date(record["date_read"], case["label_answer"],
                                                                    reference),
                "date_confident": record["date_confident"],
                "spoilage_seen": flagged if case["food_kind"] else None,
                "spoilage_checked": record["spoilage_checked"], "spoiled_share": record["spoiled_share"],
                "spoilage_ok": None if case["food_kind"] is None else flagged == case["food_truth_spoiled"],
                "reasons": record["reasons"], "summary": record["summary"],
                "seconds": round(record["wall_seconds"], 1), "inspection_id": record["id"],
                "saved_on_disk": saved,
            }
        rows.append(row)
        share = {None: "-", True: "yes", False: "no"}[row["spoilage_seen"]]
        print(f"[{n:2d}/{len(cases)}] {'OK  ' if row['ok'] else 'DIFF'} {case['title'][:44]:44s} "
              f"printed {case['label_answer']!r:14s} read {row['date_read']!r:14s} spoilage {share:3s} "
              f"expected {case['expected_verdict']!r} got {row['verdict']!r}  {row['seconds']:.0f}s", flush=True)

    with_food = [r for r in rows if r["spoilage_ok"] is not None]
    summary = {
        "n": len(rows),
        "verdict_correct": sum(r["ok"] for r in rows),
        "date_correct": sum(r["date_ok"] for r in rows),
        "spoilage_n": len(with_food),
        "spoilage_correct": sum(bool(r["spoilage_ok"]) for r in with_food),
        "saved_on_disk": sum(bool(r.get("saved_on_disk")) for r in rows),
        "errors": sum("error" in r for r in rows),
        "mean_seconds": sum(r["seconds"] for r in rows) / max(len(rows), 1),
    }
    Path(args.out).write_text(json.dumps({"summary": summary, "cases": rows}, indent=1, ensure_ascii=False),
                              encoding="utf-8")
    print(f"\nverdicts as expected {summary['verdict_correct']}/{summary['n']}   "
          f"dates right {summary['date_correct']}/{summary['n']}   "
          f"food judged right {summary['spoilage_correct']}/{summary['spoilage_n']}   "
          f"saved on disk {summary['saved_on_disk']}/{summary['n']}   "
          f"{summary['mean_seconds']:.0f} s per case")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
