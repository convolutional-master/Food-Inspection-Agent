"""Score a date reading against the label.

``exact``, ``digits`` and ``cer`` are the same rules the LLaVA v2 evaluation used, so numbers
here can be compared with the recorded ones. ``same_date`` is added: it asks whether the reading
means the same calendar date, which is what the verdict actually depends on.
"""
from __future__ import annotations

import re
from datetime import date

from .dates import parse_printed_date


def norm_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(".")


def digits(s: str) -> str:
    return re.sub(r"\D", "", s or "")


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def same_date(pred: str, gt: str, reference: date | None = None) -> bool:
    """True when both strings give the same set of calendar readings (and at least one)."""
    a = {(i.year, i.month, i.day) for i in parse_printed_date(pred, reference).interpretations}
    b = {(i.year, i.month, i.day) for i in parse_printed_date(gt, reference).interpretations}
    if not b:   # a label with no year, such as "03.31": fall back to the digits
        return digits(pred) != "" and digits(pred) == digits(gt)
    return a == b


def score(pred: str, gt: str, reference: date | None = None) -> dict:
    p, g = norm_text(pred), norm_text(gt)
    return {
        "exact": float(p == g),
        "digits": float(digits(p) != "" and digits(p) == digits(g)),
        "cer": levenshtein(p, g) / max(1, len(g)),
        "same_date": float(same_date(pred, gt, reference)),
    }


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    return {"n": n, **{k: sum(r[k] for r in rows) / n for k in ("exact", "digits", "cer", "same_date")}}
