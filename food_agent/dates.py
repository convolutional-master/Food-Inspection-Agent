"""Turn a printed expiry date into calendar dates, without guessing.

A printed date such as ``02/10/2023`` has two honest readings (2 October or 10 February).
This module returns every valid reading and says whether they agree, so the verdict code can
send a real conflict to human review instead of picking one.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date

# English month names plus the abbreviations most often seen on European packaging.
_MONTH_WORDS = {
    1: "jan january janv janvier ene enero gen gennaio",
    2: "feb february fev fevr fevrier febrero febbraio fevereiro",
    3: "mar march mars marzo marco mrz maerz",
    4: "apr april avr avril abr abril aprile",
    5: "may mai mayo mag maggio maio",
    6: "jun june juin junio giu giugno junho juni",
    7: "jul july juil juillet julio lug luglio julho juli",
    8: "aug august aout ago agosto",
    9: "sep sept september septembre septiembre set settembre setembro",
    10: "oct october octobre octubre okt oktober ott ottobre out outubro",
    11: "nov november novembre noviembre novembro",
    12: "dec december decembre dic diciembre dicembre dez dezember dezembro",
}
MONTHS = {word: number for number, words in _MONTH_WORDS.items() for word in words.split()}

_TOKEN = re.compile(r"\d+|[^\W\d_]+", re.UNICODE)
_GAP = re.compile(r"^\s*[./\-,]?\s*$")

STATUS_OK = "ok"                  # exactly one reading
STATUS_AMBIGUOUS = "ambiguous"    # several readings that give different dates
STATUS_NO_YEAR = "no_year"        # a day and month, but no year
STATUS_UNREADABLE = "unreadable"  # nothing that parses as a date


@dataclass(frozen=True)
class Interpretation:
    """One reading of the printed date. ``day`` is None when only month and year are printed."""

    year: int
    month: int
    day: int | None
    order: str

    @property
    def last_good_day(self) -> date:
        """The last day the product is still in date under this reading."""
        if self.day is None:
            return date(self.year, self.month, calendar.monthrange(self.year, self.month)[1])
        return date(self.year, self.month, self.day)

    @property
    def iso(self) -> str:
        if self.day is None:
            return f"{self.year:04d}-{self.month:02d}"
        return f"{self.year:04d}-{self.month:02d}-{self.day:02d}"


@dataclass
class ParsedDate:
    text: str
    status: str
    interpretations: list[Interpretation] = field(default_factory=list)
    matched: str = ""
    note: str = ""

    @property
    def iso(self) -> str | None:
        """The date, when there is exactly one reading."""
        return self.interpretations[0].iso if self.status == STATUS_OK else None


@dataclass(frozen=True)
class _Tok:
    kind: str      # "num" or "month"
    value: int
    digits: int    # number of digits printed; 0 for a month word
    start: int
    end: int


def _valid(year: int, month: int, day: int | None) -> bool:
    if not 2000 <= year <= 2099 or not 1 <= month <= 12:
        return False
    return day is None or 1 <= day <= calendar.monthrange(year, month)[1]


def _year(tok: _Tok) -> int | None:
    if tok.kind != "num":
        return None
    if tok.digits == 4:
        return tok.value
    if tok.digits == 2:
        return 2000 + tok.value
    return None


def _small(tok: _Tok) -> int | None:
    """A day or month number: one or two digits."""
    return tok.value if tok.kind == "num" and tok.digits <= 2 else None


def _tokens(text: str) -> list[list[_Tok]]:
    """Split the text into runs of date tokens. Any other word or odd number ends a run."""
    runs: list[list[_Tok]] = []
    run: list[_Tok] = []
    prev_end = None
    for m in _TOKEN.finditer(text):
        raw = m.group()
        toks: list[_Tok] = []
        if raw.isdigit():
            n = len(raw)
            if n in (1, 2, 4):
                toks = [_Tok("num", int(raw), n, m.start(), m.end())]
            elif n == 8:
                # 20210803 or 03082021
                parts = (4, 2, 2) if raw[:2] in ("19", "20") else (2, 2, 4)
                pos = 0
                for width in parts:
                    toks.append(_Tok("num", int(raw[pos:pos + width]), width,
                                     m.start() + pos, m.start() + pos + width))
                    pos += width
            elif n == 6:
                toks = [_Tok("num", int(raw[i:i + 2]), 2, m.start() + i, m.start() + i + 2)
                        for i in (0, 2, 4)]
        else:
            month = MONTHS.get(_fold(raw))
            if month:
                toks = [_Tok("month", month, 0, m.start(), m.end())]
        if not toks:
            if run:
                runs.append(run)
            run, prev_end = [], None
            continue
        if run and prev_end is not None and not _GAP.match(text[prev_end:toks[0].start]):
            runs.append(run)
            run = []
        run.extend(toks)
        prev_end = toks[-1].end
    if run:
        runs.append(run)
    return runs


def _fold(word: str) -> str:
    table = str.maketrans("éèêëàâäîïôöûüùçñÉÈÊËÀÂÄÎÏÔÖÛÜÙÇÑ", "eeeeaaaiioouuucneeeeaaaiioouuucn")
    return word.translate(table).lower()


def _read3(a: _Tok, b: _Tok, c: _Tok) -> list[Interpretation]:
    out: list[Interpretation] = []

    def add(year, month, day, order):
        if year is not None and month is not None and day is not None and _valid(year, month, day):
            out.append(Interpretation(year, month, day, order))

    kinds = (a.kind, b.kind, c.kind)
    if kinds == ("num", "num", "num"):
        if a.digits == 4:
            add(a.value, _small(b), _small(c), "YMD")
            if not out:
                add(a.value, _small(c), _small(b), "YDM")    # 2021.19.05: rare, but printed
        elif c.digits == 4:
            add(c.value, _small(b), _small(a), "DMY")
            add(c.value, _small(a), _small(b), "MDY")
        elif b.digits != 4:
            add(_year(a), _small(b), _small(c), "YMD")
            add(_year(c), _small(b), _small(a), "DMY")
            add(_year(c), _small(a), _small(b), "MDY")
    elif kinds == ("num", "month", "num"):       # 26 MAR 2021, 2021 JUN 12, 09 OCT 21
        if a.digits == 4:
            add(a.value, b.value, _small(c), "YMD")
        else:
            add(_year(c), b.value, _small(a), "DMY")
            if c.digits == 2:
                add(_year(a), b.value, _small(c), "YMD")
    elif kinds == ("month", "num", "num"):       # AUG 13 2021, MAY 22 21
        add(_year(c), a.value, _small(b), "MDY")
    elif kinds == ("num", "num", "month"):       # 2021 12 JUN
        if a.digits == 4:
            add(a.value, c.value, _small(b), "YDM")
    return out


def _read2(a: _Tok, b: _Tok) -> tuple[list[Interpretation], bool]:
    """Month-and-year readings, plus whether the pair could also be a day and month with no year."""
    out: list[Interpretation] = []
    day_month = False

    def add(year, month, order):
        if year is not None and month is not None and _valid(year, month, None):
            out.append(Interpretation(year, month, None, order))

    def is_day(tok):
        return _small(tok) is not None and 1 <= tok.value <= 31

    def is_month(tok):
        return _small(tok) is not None and 1 <= tok.value <= 12

    kinds = (a.kind, b.kind)
    if kinds == ("num", "num"):
        if a.digits == 4:
            add(a.value, _small(b), "YM")                    # 2022.04
        else:
            add(_year(b), _small(a), "MY")                   # 05/2022, 12/22
            if b.digits == 2:
                day_month = (is_month(a) and is_day(b)) or (is_day(a) and is_month(b))   # 03.31
    elif kinds == ("month", "num"):
        add(_year(b), a.value, "MY")                         # JUN 2023, JUN 23
        day_month = is_day(b)
    elif kinds == ("num", "month"):
        add(_year(a), b.value, "YM")                         # 2023 JUN, 23 JUN
        day_month = is_day(a)
    return out, day_month


def _distinct(items: list[Interpretation]) -> list[Interpretation]:
    seen, out = set(), []
    for it in items:
        key = (it.year, it.month, it.day)
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


def parse_printed_date(text: str, reference: date | None = None,
                       years_back: int = 10, years_ahead: int = 15) -> ParsedDate:
    """Parse the date in ``text``.

    ``reference`` (default: today) is used only to drop readings of a two-digit year that land
    far outside a plausible shelf life, for example reading ``11/11/21`` as the year 2011. If
    every reading would be dropped, all of them are kept.
    """
    text = (text or "").strip()
    if not text:
        return ParsedDate(text, STATUS_UNREADABLE, note="No date text was read.")
    reference = reference or date.today()
    lo, hi = reference.year - years_back, reference.year + years_ahead

    candidates = []   # (priority, interpretations, could_be_day_month, matched_text)
    for run in _tokens(text):
        for size in (3, 2):
            for i in range(len(run) - size + 1):
                window = run[i:i + size]
                gaps = {text[window[k].end:window[k + 1].start].strip() or " "
                        for k in range(size - 1)}
                if size == 3:
                    found, day_month = _read3(*window), False
                else:
                    found, day_month = _read2(*window)
                if not found and not day_month:
                    continue
                priority = (0 if size == 3 else 1, 0 if len(gaps) == 1 else 1, window[0].start)
                candidates.append((priority, found, day_month, text[window[0].start:window[-1].end]))
    if not candidates:
        return ParsedDate(text, STATUS_UNREADABLE, note="The text does not contain a readable date.")

    candidates.sort(key=lambda c: c[0])
    _, found, day_month, matched = candidates[0]

    found = _distinct(found)
    in_window = [it for it in found if lo <= it.year <= hi]
    if found and in_window:
        found = in_window
    elif found and day_month:
        # "03.11": March 2011 is implausible, so the only sensible reading is a day and month.
        found = []

    if not found:
        return ParsedDate(text, STATUS_NO_YEAR, matched=matched,
                          note="Only a day and month are printed; the year is missing.")
    if day_month:
        return ParsedDate(text, STATUS_AMBIGUOUS, found, matched,
                          "Could be a month and year, or a day and month with no year.")
    if len(found) > 1:
        readings = " or ".join(it.iso for it in found)
        return ParsedDate(text, STATUS_AMBIGUOUS, found, matched,
                          f"The order of day, month and year is not certain: {readings}.")
    return ParsedDate(text, STATUS_OK, found, matched)
