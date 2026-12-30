"""End to end: photos in, marked-up photos and a verdict out."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import date

from PIL import Image

from . import config
from .date_agent import AgentResult, DateAgent
from .dates import ParsedDate, parse_printed_date
from .ocr import OcrEngine
from .ollama_client import OllamaClient
from .render import mark_up
from .second_opinion import ask as ask_opinion
from .verdict import LIMITS, SpoilageFinding, Verdict, decide

# Words the written summary must never use about the food: the tool cannot know them.
_FORBIDDEN = re.compile(r"\b(safe|unsafe|edible|fit to eat|fit for consumption|healthy to eat|harmless)\b",
                        re.IGNORECASE)

# A forbidden word is allowed only when the same clause denies knowing it, before the word:
# "does not say the food is safe", "cannot tell whether it is safe".
_DENIAL = re.compile(r"\b(not|cannot|can't|doesn't|never|unable|whether)\b", re.IGNORECASE)
_CLAUSE = re.compile(r"[,;:.!?]|\b(?:so|but|and|because|therefore|which means)\b", re.IGNORECASE)

SUMMARY_PROMPT = """You explain a food inspection result to the person who uploaded the photos, in two sentences.
The verdict has already been decided by fixed rules and is shown to them. Do not change it and do not add findings.
Say what was found, using only the facts given. Plain words, no lists, no headings.
Never say the food is safe, unsafe, edible or fit to eat: this check cannot know that.

Verdict: {verdict}
Facts:
{facts}

Write the two sentences now."""

# What the code puts in front of the planner's explanation: the verdict is never the model's to state.
LEAD = {"in date": "In date.", "expired": "Expired.", "needs human review": "Needs human review."}

# Wording that would contradict the verdict the code reached.
_CONTRADICTS = {
    "in date": re.compile(r"\b(expired|out of date|past its date|has passed|date passed)\b", re.IGNORECASE),
    "expired": re.compile(r"\b(in date|not expired|has not passed|hasn't passed|still valid)\b", re.IGNORECASE),
}


def summary_is_acceptable(text: str, verdict: str) -> bool:
    """The planner's explanation is kept only if it makes no claim about safety and does not
    contradict the verdict.

    A clause may mention safety only to deny knowing it ("this does not show the food is safe").
    A denial elsewhere in the sentence does not count: "the date has not passed, so it is safe"
    is rejected.
    """
    if not text or not text.strip():
        return False
    clash = _CONTRADICTS.get(verdict.lower())
    if clash is not None and clash.search(text):
        return False
    for clause in _CLAUSE.split(text):
        word = _FORBIDDEN.search(clause)
        if word and not _DENIAL.search(clause[:word.start()]):
            return False
    return True


@dataclass
class Report:
    verdict: Verdict
    summary: str = ""                         # written by the planner from the facts; may be empty
    date: AgentResult | None = None
    parsed: ParsedDate | None = None
    spoilage: object | None = None            # SpoilageResult
    label_marked: Image.Image | None = None
    food_marked: Image.Image | None = None
    seconds: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    finding: SpoilageFinding | None = None

    def as_dict(self) -> dict:
        s = self.spoilage
        return {
            "second_look_says_spoiled": self.finding.opinion if self.finding else None,
            "second_look_saw": self.finding.opinion_note if self.finding else None,
            **self.verdict.as_dict(),
            "summary": self.summary,
            "date_read": self.date.answer if self.date else None,
            "date_confident": self.date.confident if self.date else None,
            "date_support": self.date.support if self.date else None,
            "date_box": list(self.date.date_box) if self.date and self.date.date_box else None,
            "date_steps": [{"tool": st["tool"], "args": st["args"], "result": st["result"]}
                           for st in self.date.steps] if self.date else None,
            "date_readings": [i.iso for i in self.parsed.interpretations] if self.parsed else None,
            "spoilage_checked": bool(s is not None and s.food_found),
            "spoiled_share": round(s.spoiled_fraction, 4) if s is not None and s.food_found else None,
            "spoiled_areas": s.regions if s is not None and s.food_found else None,
            "seconds": {k: round(v, 1) for k, v in self.seconds.items()},
            "notes": self.notes,
        }


class Inspector:
    """Holds the models. Build once, call ``inspect`` per item."""

    def __init__(self, spoilage_device: str = "cpu", load_spoilage: bool = True,
                 spoilage_settings=None, flag_at: float | None = None, second_opinion: bool | None = None):
        from .llava_reader import LlavaDateReader
        self.planner = OllamaClient()
        self.ocr = OcrEngine()
        self.reader = LlavaDateReader()
        self.agent = DateAgent(self.planner, self.ocr, self.reader)
        self.spoilage = None
        self.spoilage_settings = spoilage_settings      # None: the defaults in spoilage.py
        self.flag_at = config.SPOILAGE_FLAG_AT if flag_at is None else flag_at
        self.second_opinion = config.SPOILAGE_SECOND_OPINION if second_opinion is None else second_opinion
        if load_spoilage:
            from .spoilage import SpoilageDetector
            self.spoilage = SpoilageDetector(spoilage_device)

    def inspect(self, label_photo: Image.Image | None = None, food_photo: Image.Image | None = None,
                today: date | None = None, write_summary: bool = True, check_spoilage: bool = True,
                progress=None) -> Report:
        """``label_photo`` shows the printed date; ``food_photo`` shows the food itself.

        If only one photo is given it is used for both checks.
        """
        if label_photo is None and food_photo is None:
            raise ValueError("Give at least one photo.")
        progress = progress or (lambda stage: None)
        today = today or date.today()
        notes, seconds = [], {}
        one_photo = label_photo is None or food_photo is None
        label_photo = label_photo if label_photo is not None else food_photo
        food_photo = food_photo if food_photo is not None else label_photo
        if one_photo:
            notes.append("One photo was given, so it was used for both the date and the spoilage check.")

        # ---- the date --------------------------------------------------------------------
        t0 = time.time()
        progress("Reading the date")
        self.agent.reference = today
        date_res = self.agent.run(label_photo)
        seconds["date"] = time.time() - t0
        parsed = parse_printed_date(date_res.answer, today) if date_res.answer else None

        # ---- spoilage ---------------------------------------------------------------------
        finding, spoil_res = SpoilageFinding(checked=False), None
        if self.spoilage is not None and check_spoilage:
            progress("Checking the food for visible spoilage")
            t0 = time.time()
            spoil_res = self.spoilage.analyse(food_photo, self.spoilage_settings)
            seconds["spoilage"] = time.time() - t0
            if spoil_res.food_found:
                finding = SpoilageFinding(True, spoil_res.spoiled_fraction, spoil_res.regions)
            else:
                finding = SpoilageFinding(False, note="No food could be outlined in the photo.")
            if self.second_opinion:
                opinion = ask_opinion(self.planner, food_photo)
                seconds["second look"] = opinion.seconds
                finding.opinion, finding.opinion_note = opinion.spoilage_visible, opinion.what

        verdict = decide(parsed, today, finding, read_confident=date_res.confident,
                         spoilage_threshold=self.flag_at, flag_rule=config.SPOILAGE_FLAG_RULE)

        # ---- pictures ---------------------------------------------------------------------
        label_marked = mark_up(label_photo, date_res.date_box if date_res.answer else None, date_res.answer)
        food_marked = None
        if spoil_res is not None and spoil_res.food_found:
            base = label_marked if one_photo else food_photo
            # Spoiled areas are drawn only when the verdict counts spoilage as seen.
            food_marked = mark_up(base, spoil_mask=spoil_res.spoil_mask if verdict.spoilage_seen else None,
                                  food_mask=spoil_res.food_mask)
            if one_photo:
                label_marked, food_marked = food_marked, None

        report = Report(verdict, "", date_res, parsed, spoil_res, label_marked, food_marked, seconds, notes,
                        finding)
        if write_summary:
            progress("Writing the report")
            t0 = time.time()
            report.summary = self._summary(verdict)
            seconds["summary"] = time.time() - t0
        return report

    def _summary(self, verdict: Verdict) -> str:
        """Let the planner word the result. The wording is dropped if it oversteps."""
        facts = "\n".join(f"- {r}" for r in verdict.reasons) + f"\n- Limits: {LIMITS}"
        try:
            reply = self.planner.chat(
                [{"role": "user", "content": SUMMARY_PROMPT.format(verdict=verdict.verdict, facts=facts)}],
                num_predict=160)
        except Exception:
            return ""
        text = " ".join(reply.content.split())
        if not summary_is_acceptable(text, verdict.verdict):
            return ""
        return f"{LEAD[verdict.verdict]} {text}"

    def close(self) -> None:
        self.ocr.close()
        self.reader.unload()
        if self.spoilage is not None:
            self.spoilage.unload()
