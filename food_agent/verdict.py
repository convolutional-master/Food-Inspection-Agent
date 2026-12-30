"""The verdict: plain code, no model.

Three outcomes only: "in date", "expired" or "needs human review". The code never says food is
safe. "In date" means the printed date has not passed, and nothing more.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from .dates import (STATUS_AMBIGUOUS, STATUS_NO_YEAR, STATUS_OK, STATUS_UNREADABLE, ParsedDate)

IN_DATE = "in date"
EXPIRED = "expired"
REVIEW = "needs human review"

# Above this outlined share the report stops quoting a number: on the test photos an outline this
# large is usually the whole cut face or the whole fruit, not the spoiled part.
MOST_OF_THE_FOOD = 0.6

LIMITS = ("This checks the printed date and visible spoilage only. It cannot detect bacteria, "
          "smell or taste, and it does not say the food is safe to eat.")


@dataclass
class SpoilageFinding:
    """What the spoilage step saw in the food photo."""

    checked: bool = False                  # False when no food photo was given
    spoiled_fraction: float = 0.0          # share of the visible food surface marked spoiled
    regions: int = 0
    note: str = ""
    # The planner's yes/no answer about the whole photo: True, False, or None when not asked.
    opinion: bool | None = None
    opinion_note: str = ""


@dataclass
class Verdict:
    verdict: str
    reasons: list[str] = field(default_factory=list)
    date_iso: str | None = None
    limits: str = LIMITS
    spoilage_seen: bool = False

    def as_dict(self) -> dict:
        return {"verdict": self.verdict, "reasons": self.reasons,
                "date": self.date_iso, "limits": self.limits, "spoilage_seen": self.spoilage_seen}


def _date_state(parsed: ParsedDate | None, today: date, read_confident: bool):
    """Return (state, reasons, iso) where state is IN_DATE, EXPIRED or None for unknown."""
    if parsed is None or parsed.status == STATUS_UNREADABLE:
        return None, ["No expiry date could be read from the photo."], None
    if parsed.status == STATUS_NO_YEAR:
        return None, [f"The printed date \"{parsed.text}\" has no year."], None
    if not read_confident:
        return None, [f"The date was read as \"{parsed.text}\", but the reading is not reliable."], None

    outcomes = {EXPIRED if today > it.last_good_day else IN_DATE for it in parsed.interpretations}
    if parsed.status == STATUS_OK:
        it = parsed.interpretations[0]
        state = outcomes.pop()
        if state == EXPIRED:
            return state, [f"The printed date {it.iso} passed before {today.isoformat()}."], it.iso
        return state, [f"The printed date {it.iso} has not passed as of {today.isoformat()}."], it.iso

    assert parsed.status == STATUS_AMBIGUOUS
    readings = " or ".join(it.iso for it in parsed.interpretations)
    could_lack_year = "no year" in parsed.note
    if len(outcomes) == 1 and not could_lack_year:
        state = outcomes.pop()
        word = "has passed" if state == EXPIRED else "has not passed"
        return state, [f"The printed date \"{parsed.text}\" could mean {readings}; "
                       f"either way it {word} as of {today.isoformat()}."], None
    return None, [f"The printed date \"{parsed.text}\" is ambiguous. {parsed.note}"], None


def decide(parsed: ParsedDate | None, today: date | None = None,
           spoilage: SpoilageFinding | None = None, read_confident: bool = True,
           spoilage_threshold: float = 0.01, flag_rule: str = "second_look") -> Verdict:
    """Combine the date reading and the spoilage finding into one verdict.

    Order of rules:
      1. A date that has clearly passed is "expired", whatever else was seen.
      2. Visible spoilage goes to human review. ``flag_rule`` says what counts as seen:
         "second_look"  the yes/no look at the whole photo decides; the outlines show where
         "either"       an outlined area or a "yes" is enough
         "outline"      only an outlined area counts
         When the look gave no answer, the outlined share decides under every rule.
      3. A date that is missing, unreliable or ambiguous goes to human review.
      4. Otherwise "in date".
    """
    today = today or date.today()
    spoilage = spoilage or SpoilageFinding()
    state, reasons, iso = _date_state(parsed, today, read_confident)

    outlined = spoilage.checked and spoilage.spoiled_fraction >= spoilage_threshold
    said = spoilage.opinion is True
    if spoilage.opinion is None or flag_rule == "outline":
        spoiled = outlined
    elif flag_rule == "either":
        spoiled = outlined or said
    else:
        spoiled = said
    seen = f" ({spoilage.opinion_note})" if spoilage.opinion_note else ""
    area = (f"about {spoilage.spoiled_fraction:.0%} of the food surface "
            f"({spoilage.regions} area{'s' if spoilage.regions != 1 else ''})")
    if spoiled and said and outlined and spoilage.spoiled_fraction >= MOST_OF_THE_FOOD:
        # The outline has swallowed most of the food: spoiled and sound parts were not told apart.
        spoil_reason = (f"Visible spoilage was seen on the food{seen}. The outline covers most of the food, "
                        "so how much of it is spoiled is unclear.")
    elif spoiled and said and outlined:
        spoil_reason = (f"Visible spoilage was seen on the food{seen}. The outlined areas cover {area}; "
                        "the outline is approximate.")
    elif spoiled and said:
        spoil_reason = f"Visible spoilage was seen on the food{seen}, though no spoiled area could be outlined."
    elif spoiled:
        spoil_reason = f"Visible spoilage covers {area}."
    elif spoilage.checked or spoilage.opinion is False:
        spoil_reason = "No visible spoilage was found on the food photo."
        if outlined:
            spoil_reason += " Some marks were outlined, but the look at the whole photo judged them not to be spoilage."
    else:
        spoil_reason = "No food photo was checked for spoilage."
    if spoilage.note:
        spoil_reason += " " + spoilage.note

    if state == EXPIRED:
        return Verdict(EXPIRED, reasons + [spoil_reason], iso, spoilage_seen=spoiled)
    if spoiled:
        return Verdict(REVIEW, [spoil_reason] + reasons, iso, spoilage_seen=True)
    if state is None:
        return Verdict(REVIEW, reasons + [spoil_reason], iso)
    return Verdict(IN_DATE, reasons + [spoil_reason], iso)
