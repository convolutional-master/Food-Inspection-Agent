"""Real photos with known answers, paired into cases.

Used two ways: the web page offers a few as "try a sample", and the end-to-end test runs all of
them and checks the verdict. Label photos come from the ExpDate test photos; food photos come
from the held-out part of the spoilage sets. Nothing here is synthetic.

Every label in the data is from 2021-2025, so each case sets its own "compare with" date, a few
weeks before or after the printed date, to exercise both "in date" and "expired".
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

from . import config
from .dates import STATUS_AMBIGUOUS, STATUS_NO_YEAR, STATUS_OK, parse_printed_date
from .evalset import date_sample
from .spoilage_data import item_path, load_sets
from .verdict import SpoilageFinding, decide

FOOD_KINDS = {
    "fresh apple half": lambda i: i["kind"] == "goldendot" and i["landmark"] == 0,
    "mouldy apple half": lambda i: i["kind"] == "goldendot" and i["landmark"] == 15,
    "lightly mouldy apple half": lambda i: i["kind"] == "goldendot" and i["landmark"] == 5,
    "clean lemon": lambda i: i["kind"] == "lemon" and i["group"] == "clean",
    "mouldy lemon": lambda i: i["kind"] == "lemon" and i["group"] == "mould",
    "fresh fruit": lambda i: i["kind"] == "fruit" and not i["spoiled"],
    "rotten fruit": lambda i: i["kind"] == "fruit" and i["spoiled"],
}
SPOILED_KINDS = {"mouldy apple half", "lightly mouldy apple half", "mouldy lemon", "rotten fruit"}


@lru_cache(maxsize=1)
def _pools() -> tuple[dict, dict]:
    labels = {STATUS_OK: [], STATUS_AMBIGUOUS: [], STATUS_NO_YEAR: []}
    for p in date_sample():
        parsed = parse_printed_date(p["answer"], config.EVAL_REFERENCE)
        status = parsed.status
        # "One reading" must hold whatever the compare date is: a two-digit year such as
        # "11/11/21" reads as one date in 2026 but as two in 2021.
        if status == STATUS_OK and parse_printed_date(p["answer"], date(2019, 1, 1)).status != STATUS_OK:
            status = STATUS_AMBIGUOUS
        if status in labels:
            labels[status].append((p, parsed))
    foods = {name: [i for i in load_sets()["test"] if test(i)] for name, test in FOOD_KINDS.items()}
    return labels, foods


def _case(case_id: str, title: str, label, food_kind: str | None, food_index: int,
          offset_days: int | None) -> dict:
    labels, foods = _pools()
    photo, parsed = label
    # The compare date is set from the first reading of the printed date.
    days = sorted(it.last_good_day for it in parsed.interpretations) or [date(2022, 1, 1)]
    if offset_days is None:          # between the readings, so that they disagree
        today = days[0] + (days[-1] - days[0]) / 2
    else:                            # clear of every reading, on the side asked for
        today = (days[-1] if offset_days > 0 else days[0]) + timedelta(days=offset_days)
    item = foods[food_kind][food_index % len(foods[food_kind])] if food_kind else None
    truth_spoiled = food_kind in SPOILED_KINDS
    finding = SpoilageFinding(checked=item is not None, spoiled_fraction=1.0 if truth_spoiled else 0.0,
                              regions=1 if truth_spoiled else 0)
    expected = decide(parse_printed_date(photo["answer"], today), today, finding)
    return {
        "id": case_id, "title": title,
        # What the page shows. The page checks against today, so the name says what is in the
        # photos and not what the verdict should be.
        "page_title": f"Label {photo['answer']}, {food_kind or 'no food photo'}",
        "label_path": str(photo["full"]["image"]), "label_source": photo["source"],
        "label_answer": photo["answer"],
        "food_path": str(item_path(item)) if item else None, "food_kind": food_kind,
        "food_truth_spoiled": truth_spoiled if item else None,
        "compare_with": today.isoformat(),
        "expected_verdict": expected.verdict,
    }


@lru_cache(maxsize=1)
def test_cases() -> list[dict]:
    """About twenty cases covering the verdict rules."""
    labels, _ = _pools()
    ok, amb, noyear = labels[STATUS_OK], labels[STATUS_AMBIGUOUS], labels[STATUS_NO_YEAR]
    plan = [
        # (label, food kind, food index, days after the printed date, title)
        (ok[0], "fresh fruit", 0, -20, "In date, fresh fruit"),
        (ok[1], "fresh fruit", 1, 20, "Expired, fresh fruit"),
        (ok[2], "fresh apple half", 0, -30, "In date, fresh apple"),
        (ok[3], "mouldy apple half", 0, -30, "In date, mouldy apple"),
        (ok[4], "mouldy apple half", 1, 30, "Expired, mouldy apple"),
        (ok[5], "lightly mouldy apple half", 0, -15, "In date, first mould spots"),
        (ok[6], "clean lemon", 0, -10, "In date, clean lemon"),
        (ok[7], "mouldy lemon", 0, -10, "In date, mouldy lemon"),
        (ok[8], "mouldy lemon", 1, 45, "Expired, mouldy lemon"),
        (ok[9], "rotten fruit", 0, -25, "In date, rotten fruit"),
        (ok[10], "rotten fruit", 1, 25, "Expired, rotten fruit"),
        (ok[11], "fresh fruit", 2, 0, "Checked on the printed day itself"),
        (ok[12], None, 0, -40, "Label only, in date"),
        (ok[13], None, 0, 40, "Label only, expired"),
        (ok[14], "clean lemon", 1, 400, "Long expired, clean lemon"),
        (ok[15], "fresh apple half", 1, -400, "A year in date, fresh apple"),
        (amb[0], "fresh fruit", 3, 500, "Day/month order unclear, expired either way"),
        (amb[1], "clean lemon", 2, -500, "Day/month order unclear, in date either way"),
        (amb[2], "fresh fruit", 4, None, "Day/month order unclear, readings disagree"),
    ]
    if noyear:
        plan.append((noyear[0], "fresh fruit", 5, 0, "Printed date has no year"))
    return [_case(f"case{n:02d}", title, label, kind, idx, days)
            for n, (label, kind, idx, days, title) in enumerate(plan, 1)]


def expected_on(case: dict, today: date) -> str:
    """The verdict a case should get when compared with ``today``, from the true label and food."""
    spoiled = bool(case["food_truth_spoiled"])
    finding = SpoilageFinding(checked=case["food_path"] is not None, spoiled_fraction=1.0 if spoiled else 0.0,
                              regions=1 if spoiled else 0)
    return decide(parse_printed_date(case["label_answer"], today), today, finding).verdict


def demo_cases() -> list[dict]:
    """A handful for the web page."""
    wanted = ("In date, fresh fruit", "Expired, fresh fruit", "In date, mouldy apple",
              "In date, mouldy lemon", "Label only, in date", "Day/month order unclear, readings disagree")
    return [c for c in test_cases() if c["title"] in wanted]
