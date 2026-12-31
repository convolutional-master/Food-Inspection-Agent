"""Check the rule "a printed date before today is never in date", through the running app.

Start the app first (python server.py), then:

    python scripts/10_today_check.py

Nothing here sends a compare date, so the app uses today's date, as the page does.

Part 1, real photos: label photos from the ExpDate test set (the 100 further photos). Their
printed dates are all in the past, so none may come back "in date".

Part 2, generated labels: no real photo carries a date in the future, so this part draws plain
labels with dates around today (yesterday, today, tomorrow and further out) and checks the
verdict flips exactly at today. These are drawn pictures, not photographs.

Results go to results/today_check.json; the pictures of part 2 to results/today_check/.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from food_agent import config  # noqa: E402
from food_agent.dates import parse_printed_date  # noqa: E402
from food_agent.evalset import fresh_sample  # noqa: E402
from food_agent.scoring import same_date  # noqa: E402
from food_agent.verdict import EXPIRED, IN_DATE, decide  # noqa: E402

FONTS = Path(r"C:\Windows\Fonts")
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def inspect(base: str, name: str, data: bytes) -> dict:
    """Upload one label photo with no compare date and wait for the saved report."""
    resp = requests.post(f"{base}/api/inspect", files={"label": (name, data, "image/jpeg")},
                         data={"check_spoilage": "false"}, timeout=60)
    resp.raise_for_status()
    job = resp.json()["job"]
    while True:
        j = requests.get(f"{base}/api/jobs/{job}", timeout=30).json()
        if j["status"] == "done":
            return requests.get(f"{base}/api/inspections/{j['inspection_id']}", timeout=30).json()
        if j["status"] == "error":
            return {"error": j.get("error"), "verdict": None}
        time.sleep(1.0)


def draw_label(text: str, caption: str, tint: tuple[int, int, int]) -> bytes:
    """A plain product label with a printed date: a drawn picture, not a photograph."""
    img = Image.new("RGB", (1100, 760), tint)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([90, 90, 1010, 670], radius=36, fill=(250, 248, 242), outline=(60, 60, 60), width=3)
    big = ImageFont.truetype(str(FONTS / "arialbd.ttf"), 64)
    mid = ImageFont.truetype(str(FONTS / "arial.ttf"), 40)
    stamp = ImageFont.truetype(str(FONTS / "consola.ttf"), 78)
    d.text((140, 130), "OAT BISCUITS", font=big, fill=(40, 60, 40))
    d.text((140, 215), "Net weight 200 g   Store in a cool, dry place", font=mid, fill=(70, 70, 70))
    d.text((140, 275), "Ingredients: oats, wheat flour, sugar, butter, salt", font=mid, fill=(70, 70, 70))
    d.line([140, 350, 960, 350], fill=(150, 150, 150), width=2)
    d.text((140, 390), caption, font=mid, fill=(30, 30, 30))
    d.text((140, 455), text, font=stamp, fill=(20, 20, 20))
    d.text((140, 590), "LOT B7K204", font=mid, fill=(90, 90, 90))
    img = img.rotate(-2.5, resample=Image.BICUBIC, expand=True, fillcolor=tint).filter(ImageFilter.GaussianBlur(0.6))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def generated_cases(today: date) -> list[dict]:
    """Only formats with one reading (four-digit year first, or a month name), so the expected
    verdict follows from the offset alone and not from the parser under test."""
    def dotted(d): return d.strftime("%Y.%m.%d")
    def dashed(d): return d.strftime("%Y-%m-%d")
    def named(d): return f"{d.day:02d} {MONTHS[d.month - 1]} {d.year}"
    plan = [(-400, dotted, "EXP"), (-30, dashed, "BEST BEFORE"), (-1, dotted, "EXP"), (-1, named, "USE BY"),
            (0, dotted, "EXP"), (0, named, "USE BY"), (1, dotted, "EXP"), (1, dashed, "BEST BEFORE"),
            (30, named, "USE BY"), (200, dotted, "EXP")]
    tints = [(196, 214, 190), (214, 200, 180), (186, 204, 220), (224, 214, 186)]
    out = []
    for n, (offset, fmt, caption) in enumerate(plan):
        day = today + timedelta(days=offset)
        out.append({"offset_days": offset, "printed": fmt(day), "true_date": day.isoformat(), "caption": caption,
                    "expected": EXPIRED if offset < 0 else IN_DATE,
                    "image": draw_label(fmt(day), caption, tints[n % len(tints)]),
                    "name": f"generated_{n:02d}_{'minus' if offset < 0 else 'plus'}{abs(offset)}.jpg"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8600")
    ap.add_argument("--real", type=int, default=30, help="how many real label photos")
    args = ap.parse_args()
    status = requests.get(f"{args.base}/api/status", timeout=10).json()
    today = date.fromisoformat(status["today"])
    if today != date.today():
        raise SystemExit(f"The app says today is {today}, this computer says {date.today()}.")
    print(f"today is {today}; no compare date is sent\n")

    # ---- part 1: real label photos -------------------------------------------------------
    real = []
    for n, p in enumerate(fresh_sample(100)[:args.real], 1):
        path = Path(p["full"]["image"])
        expected = decide(parse_printed_date(p["answer"], today), today, None).verdict
        r = inspect(args.base, path.name, path.read_bytes())
        row = {"source": p["source"], "printed": p["answer"], "expected": expected, "verdict": r.get("verdict"),
               "date_read": r.get("date_read"), "date": r.get("date"), "confirmed": r.get("date_confident"),
               "compared_with": r.get("compared_with"), "inspection_id": r.get("id"), "error": r.get("error"),
               "read_right": bool(r.get("date_read")) and same_date(r["date_read"], p["answer"], today)}
        real.append(row)
        flag = "FALSE IN DATE" if row["verdict"] == IN_DATE and expected != IN_DATE else \
            "ok  " if row["verdict"] == expected else "diff"
        print(f"[{n:2d}/{args.real}] {flag} {p['source']}  printed {p['answer']!r:16} read {row['date_read']!r:16} "
              f"expected {expected!r} got {row['verdict']!r}", flush=True)

    # ---- part 2: generated labels around today -------------------------------------------
    folder = config.RESULTS / "today_check"
    folder.mkdir(parents=True, exist_ok=True)
    made = []
    print()
    for n, c in enumerate(generated_cases(today), 1):
        (folder / c["name"]).write_bytes(c["image"])
        r = inspect(args.base, c["name"], c["image"])
        row = {k: c[k] for k in ("offset_days", "printed", "true_date", "caption", "expected", "name")}
        row.update({"verdict": r.get("verdict"), "date_read": r.get("date_read"), "date": r.get("date"),
                    "confirmed": r.get("date_confident"), "compared_with": r.get("compared_with"),
                    "inspection_id": r.get("id"), "error": r.get("error")})
        made.append(row)
        flag = "FALSE IN DATE" if row["verdict"] == IN_DATE and c["expected"] != IN_DATE else \
            "ok  " if row["verdict"] == c["expected"] else "diff"
        print(f"[{n:2d}/10] {flag} {c['offset_days']:+5d} days  printed {c['printed']!r:14} read {row['date_read']!r:14} "
              f"expected {c['expected']!r} got {row['verdict']!r}", flush=True)

    def tally(rows):
        return {"n": len(rows), "as_expected": sum(r["verdict"] == r["expected"] for r in rows),
                "wrongly_in_date": sum(r["verdict"] == IN_DATE and r["expected"] != IN_DATE for r in rows),
                "wrongly_expired": sum(r["verdict"] == EXPIRED and r["expected"] == IN_DATE for r in rows),
                "compared_with_today": sum(r["compared_with"] == today.isoformat() for r in rows),
                "errors": sum(bool(r["error"]) for r in rows),
                "verdicts": {v: sum(r["verdict"] == v for r in rows) for v in sorted({str(r["verdict"]) for r in rows})}}

    out = {"today": today.isoformat(), "real": {**tally(real), "rows": real},
           "generated": {**tally(made), "rows": made}}
    path = config.RESULTS / "today_check.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for name in ("real", "generated"):
        t = out[name]
        print(f"\n{name}: {t['as_expected']}/{t['n']} as expected, wrongly in date {t['wrongly_in_date']}, "
              f"wrongly expired {t['wrongly_expired']}, compared with today {t['compared_with_today']}/{t['n']}, "
              f"verdicts {t['verdicts']}")
    print(f"wrote {path}")
    sys.exit(1 if out["real"]["wrongly_in_date"] or out["generated"]["wrongly_in_date"] else 0)


if __name__ == "__main__":
    main()
