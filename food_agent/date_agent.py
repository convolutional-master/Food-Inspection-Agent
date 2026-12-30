"""The date agent: Qwen3-VL plans, tools look, LLaVA reads.

A small loop. Each turn the planner calls one tool; the loop runs it and shows the result.
It stops when the planner calls ``answer`` or the step limit is reached. Every step is recorded
in a trace that can be saved as JSON.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from PIL import Image

from . import config
from .dates import STATUS_AMBIGUOUS, STATUS_OK, parse_printed_date
from .date_pipeline import pick_date_box
from .image_ops import ENHANCE_MODES
from .ocr import OcrEngine, TextBox
from .ollama_client import OllamaClient, image_to_b64, tool_spec
from .scoring import same_date
from .views import REGIONS, View, region_box

MAX_STEPS = 8
MARGINS = {"tight": 0.5, "normal": 1.0, "wide": 2.0}
MAX_LISTED_BOXES = 30

SYSTEM_PROMPT = """You find and read the expiry date printed on a photo of a packaged product.
You work by calling tools, exactly one tool per turn. You always see the current view.

Before the tools, you took a first look at the whole photo. Its reading is given to you. A first look can misread small print or pick the wrong date, so treat it as one source to be checked, not as the answer.

Tools
- find_text: OCR on the current view. Lists text boxes with an id. Boxes that look like a date are marked, and so are boxes that match your first look.
- zoom: crop the current view around one text box (by id). margin is tight, normal or wide.
- zoom_region: crop the current view to a named region, when OCR found no date there.
- rotate: turn the current view clockwise by 90, 180 or 270 degrees, when print is sideways or upside down.
- enhance: contrast (faint or embossed print), sharpen (blur), upscale (tiny print), invert (light print on dark), gray (busy colours).
- read_date: a specialist date reader reads the current view. It is accurate on a zoomed view of the date and guesses on anything else.
- reset: go back to the whole photo.
- answer: give the final date and stop.

There are three sources: your first look, the OCR text of a box, and read_date on a zoomed view.

How to work
1. Call find_text first.
2. If a box matches your first look, two sources agree: call answer with that date.
3. Otherwise pick the expiry date box. If the label prints two dates, the expiry date is the later one, or the one beside words such as EXP, BEST BEFORE, USE BY, 유통기한, 까지. A production or packing date is not the answer. zoom on the box, then call read_date.
4. If find_text shows no date at all, the print may be dotted, faint, small or turned. Use zoom_region on the part of the photo where you see the date, or rotate, then find_text or read_date again.
5. Call answer as soon as two sources give the same date. If the sources still disagree after a few tries, answer with the reading you can see most clearly in a zoomed view, and say so in the reason.
6. Only zoom on a box that could be a date. Never run read_date on a view that does not show the date.

Rules for the answer
- Give the date exactly as printed: same digits, same order, same separators. Do not reformat it and do not add words.
- If there is no date on the photo, answer with an empty date_text.
- You have a limited number of tool calls."""


def tool_list() -> list[dict]:
    return [
        tool_spec("find_text", "Run OCR on the current view and list the text boxes found, each with an id."),
        tool_spec("zoom", "Crop the current view around a text box from the last find_text.",
                  {"text_id": {"type": "integer", "description": "id of the text box"},
                   "margin": {"type": "string", "enum": list(MARGINS),
                              "description": "how much surrounding area to keep; default normal"}},
                  ["text_id"]),
        tool_spec("zoom_region", "Crop the current view to a named region.",
                  {"region": {"type": "string", "enum": list(REGIONS)}}, ["region"]),
        tool_spec("rotate", "Rotate the current view clockwise.",
                  {"degrees": {"type": "integer", "enum": [90, 180, 270]}}, ["degrees"]),
        tool_spec("enhance", "Make the print in the current view easier to read.",
                  {"mode": {"type": "string", "enum": list(ENHANCE_MODES)}}, ["mode"]),
        tool_spec("read_date", "Ask the specialist date reader to read the date in the current view."),
        tool_spec("reset", "Go back to the whole photo."),
        tool_spec("answer", "Give the final expiry date exactly as printed, and stop.",
                  {"date_text": {"type": "string", "description": "the date exactly as printed, or empty"},
                   "reason": {"type": "string", "description": "one short sentence"}},
                  ["date_text"]),
    ]


@dataclass
class AgentResult:
    answer: str = ""
    reason: str = ""
    ended: str = ""                      # "answer", "step_limit", "no_tool_call", "error"
    first_look: str = ""                 # the planner's own reading of the whole photo
    steps: list[dict] = field(default_factory=list)
    readings: list[str] = field(default_factory=list)       # every read_date result
    ocr_dates: list[str] = field(default_factory=list)      # OCR text of boxes that were zoomed on
    ocr_seen: list[str] = field(default_factory=list)       # date-like OCR text on views other than the whole photo
    ocr_seen_boxes: list[tuple] = field(default_factory=list)   # where each was, in original photo pixels
    date_box: tuple[int, int, int, int] | None = None       # in original photo pixels
    support: dict = field(default_factory=dict)             # which sources agree with the answer
    confident: bool = False
    seconds: float = 0.0
    planner_tokens: int = 0

    def as_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


class DateAgent:
    def __init__(self, planner: OllamaClient, ocr: OcrEngine, reader, max_steps: int = MAX_STEPS,
                 reference: date | None = None, model_max_side: int = 1280):
        self.planner = planner
        self.ocr = ocr
        self.reader = reader
        self.max_steps = max_steps
        self.reference = reference
        self.model_max_side = model_max_side

    # ---- helpers --------------------------------------------------------------------------
    def _encode(self, view: View) -> str:
        """Encode the view for the planner. Small crops are enlarged so the print is visible."""
        img = view.image
        if max(img.size) < 448:
            scale = 448 / max(img.size)
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
        return image_to_b64(img, max_side=self.model_max_side)

    @staticmethod
    def _strip_old_images(messages: list[dict]) -> list[dict]:
        """Send only the newest image; earlier views are replaced by a note. Keeps the context small."""
        last = max((i for i, m in enumerate(messages) if m.get("images")), default=-1)
        out = []
        for i, m in enumerate(messages):
            if m.get("images") and i != last:
                m = {k: v for k, v in m.items() if k != "images"}
                m["content"] = (m.get("content") or "") + " [earlier view not shown again]"
            out.append(m)
        return out

    def _matches(self, text: str, reading: str) -> bool:
        return bool(text and reading) and same_date(text, reading, self.reference)

    def _list_boxes(self, boxes: list[TextBox], first_look: str = "") -> list[dict]:
        match = {b.id for b in boxes if b.date_like and self._matches(b.text, first_look)}
        first = [b for b in boxes if b.date_like or b.keyword]
        rest = [b for b in boxes if not (b.date_like or b.keyword)]
        shown = (first + rest)[:MAX_LISTED_BOXES]
        out = []
        for b in sorted(shown, key=lambda b: b.id):
            d = b.brief()
            d["text"] = d["text"][:48]
            if b.id in match:
                d["matches_first_look"] = True
            out.append(d)
        return out

    def first_look(self, image: Image.Image) -> tuple[str, float]:
        """The planner reads the whole photo once, with no tools."""
        t0 = time.time()
        reply = self.planner.chat([{"role": "user", "content": config.LLAVA_QUESTION,
                                    "images": [image_to_b64(image, max_side=self.model_max_side)]}],
                                  num_predict=48)
        text = reply.content.strip().strip("*`\"' ")
        if len(text) > 24 or "\n" in text:        # a sentence instead of a date: keep the date part
            text = parse_printed_date(text, self.reference).matched
        return text, time.time() - t0

    # ---- the loop -------------------------------------------------------------------------
    def run(self, image: Image.Image, first_boxes: list[TextBox] | None = None,
            save_dir: Path | None = None) -> AgentResult:
        """Run on one photo. ``first_boxes`` is a saved OCR result for the whole photo, if any."""
        t_start = time.time()
        res = AgentResult()
        full = View(image.convert("RGB"))
        view = full
        boxes: list[TextBox] = []          # from the last find_text on the current view
        focus_box = None                   # the zoomed text box, in original photo pixels
        if save_dir:
            save_dir.mkdir(parents=True, exist_ok=True)

        try:
            res.first_look, look_s = self.first_look(full.image)
        except Exception as exc:
            res.first_look, look_s = "", 0.0
            res.reason = f"first look failed: {exc}"
        res.steps.append({"step": 0, "tool": "first_look", "args": {},
                          "result": {"reading": res.first_look}, "seconds": round(look_s, 2)})
        looked = (f"Your first look read the date as \"{res.first_look}\"." if res.first_look
                  else "Your first look did not find a date.")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": (f"Here is the photo ({view.size[0]} x {view.size[1]} px). {looked} "
                         f"Check it with the tools. You have {self.max_steps} tool calls."),
             "images": [self._encode(view)]},
        ]
        tools = tool_list()
        nudged = False

        while self._tool_steps(res) < self.max_steps:
            t0 = time.time()
            try:
                reply = self.planner.chat(self._strip_old_images(messages), tools=tools, num_predict=256)
            except Exception as exc:
                res.ended = "error"
                res.reason = f"planner failed: {exc}"
                break
            res.planner_tokens += reply.prompt_tokens + reply.output_tokens

            if not reply.tool_calls:
                # A bare text reply. Accept it if it is a date; otherwise ask once for a tool call.
                text = reply.content.strip()
                if text and parse_printed_date(text, self.reference).status in (STATUS_OK, STATUS_AMBIGUOUS) \
                        and len(text) <= 24:
                    res.answer, res.ended = text, "answer"
                    res.steps.append({"step": len(res.steps), "tool": "(text reply)", "args": {},
                                      "result": {"date_text": text}, "seconds": round(time.time() - t0, 2)})
                    break
                if nudged:
                    res.ended = "no_tool_call"
                    break
                nudged = True
                messages.append({"role": "assistant", "content": reply.content})
                messages.append({"role": "user", "content": "Call one tool now. Use answer when you are done."})
                continue

            call = reply.tool_calls[0]
            name, args = call.name, call.arguments or {}
            step = {"step": len(res.steps), "tool": name, "args": args,
                    "view_before": view.label, "thought": reply.content}
            new_view, result = None, {}
            try:
                if name == "find_text":
                    if view is full and first_boxes is not None:
                        boxes, ocr_ms = first_boxes, 0.0
                    else:
                        boxes, ocr_ms = self.ocr.find_text(view.image)
                        if view is full:
                            first_boxes = boxes      # kept: the agreement check uses them at the end
                    if view is not full:
                        # Date-like text read on a zoomed, rotated or enhanced view is OCR evidence too.
                        for b in boxes:
                            if b.date_like:
                                res.ocr_seen.append(b.text)
                                res.ocr_seen_boxes.append(view.to_original(b.box))
                    listed = self._list_boxes(boxes, res.first_look)
                    result = {"view": view.label, "size": list(view.size), "boxes": listed}
                    if len(boxes) > len(listed):
                        result["note"] = f"{len(boxes) - len(listed)} more boxes not listed"
                    if not any(b.date_like for b in boxes):
                        result["hint"] = ("No box looks like a date. The date may be small, sideways or faint: "
                                          "try rotate, zoom_region or enhance, then find_text again.")
                    step["ocr_ms"] = ocr_ms
                elif name == "zoom":
                    box = next((b for b in boxes if b.id == int(args.get("text_id", -1))), None)
                    if box is None:
                        raise ValueError("No text box with that id in the current view. Call find_text first.")
                    margin = MARGINS.get(str(args.get("margin", "normal")), 1.0)
                    focus_box = view.to_original(box.box)
                    res.ocr_dates.append(box.text)
                    new_view = view.crop(box.box, margin, label=f"zoom on \"{box.text[:24]}\"")
                    result = {"ok": True, "ocr_text_of_box": box.text, "size": list(new_view.size)}
                elif name == "zoom_region":
                    region = str(args.get("region", ""))
                    if region not in REGIONS:
                        raise ValueError(f"region must be one of {', '.join(REGIONS)}.")
                    new_view = view.crop(region_box(view, region), margin=0.0, label=f"{region} of {view.label}")
                    result = {"ok": True, "size": list(new_view.size)}
                elif name == "rotate":
                    new_view = view.rotate(int(args.get("degrees", 0)))
                    result = {"ok": True, "size": list(new_view.size)}
                elif name == "enhance":
                    new_view = view.enhance(str(args.get("mode", "")))
                    result = {"ok": True, "size": list(new_view.size)}
                elif name == "read_date":
                    reading = self.reader.read_one(view.image)
                    res.readings.append(reading)
                    result = {"reading": reading}
                    if view is full:
                        result["note"] = "This was read from the whole photo, which is unreliable. Zoom first."
                elif name == "reset":
                    new_view = full
                    result = {"ok": True, "size": list(full.size)}
                elif name == "answer":
                    res.answer = str(args.get("date_text", "") or "").strip()
                    res.reason = str(args.get("reason", "") or "")
                    res.ended = "answer"
                    result = {"date_text": res.answer}
                else:
                    raise ValueError(f"Unknown tool {name!r}.")
            except Exception as exc:
                result = {"error": str(exc)}

            step["result"] = result
            step["seconds"] = round(time.time() - t0, 2)
            if new_view is not None:
                view, boxes = new_view, []
                if view is full:
                    focus_box = None
                step["view_after"] = view.label
                if save_dir:
                    name_img = f"step{step['step']:02d}_{name}.jpg"
                    view.image.save(save_dir / name_img, quality=88)
                    step["image"] = name_img
            res.steps.append(step)
            if res.ended:
                break

            left = self.max_steps - self._tool_steps(res)
            messages.append(reply.raw_message)
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result, ensure_ascii=False)})
            if new_view is not None:
                messages.append({"role": "user",
                                 "content": f"Current view: {view.label} ({view.size[0]} x {view.size[1]} px). "
                                            f"{left} tool calls left.",
                                 "images": [self._encode(view)]})
            elif left <= 2:
                messages.append({"role": "user", "content": f"{left} tool calls left. Answer soon."})

        if not res.ended:
            res.ended = "step_limit"
        if res.ended != "answer":
            # Out of steps or no tool call: the choice is made in code just below.
            res.answer = ""
            res.reason = res.reason or f"Stopped ({res.ended}); used the best-supported reading."

        # Keep only the date itself: the planner sometimes copies a keyword with it ("EXP 05/2022").
        matched = parse_printed_date(res.answer, self.reference).matched if res.answer else ""
        if matched and matched != res.answer:
            res.steps.append({"step": len(res.steps), "tool": "(trim answer)", "args": {},
                              "result": {"from": res.answer, "to": matched}, "seconds": 0.0})
            res.answer = matched

        # The planner proposes, code decides. An answer that fewer than two sources give is
        # replaced by a reading that two sources share, else by the first look at the whole
        # photo, which is the strongest single source (see results/date_baselines.json). It
        # stays unconfirmed either way, so the verdict sends it to a person.
        if self._support(res, res.answer, first_boxes)[0] < 2:
            pool = ([res.first_look] + list(reversed(res.readings)) + list(reversed(res.ocr_dates))
                    + list(reversed(res.ocr_seen)))
            pool = [parse_printed_date(r, self.reference).matched or r for r in pool
                    if r and parse_printed_date(r, self.reference).interpretations]
            if not pool:
                picked = pick_date_box(first_boxes or boxes, self.reference)
                pool = [picked.text] if picked else []
            best = next((a for a in pool if self._support(res, a, first_boxes)[0] >= 2), pool[0] if pool else "")
            if best and best != res.answer:
                res.steps.append({"step": len(res.steps), "tool": "(code check)", "args": {},
                                  "result": {"from": res.answer, "to": best,
                                             "why": "fewer than two sources gave the planner's answer"},
                                  "seconds": 0.0})
                res.answer = best
        self._finish(res, view, full, focus_box, first_boxes)
        res.seconds = round(time.time() - t_start, 2)
        return res

    @staticmethod
    def _tool_steps(res: AgentResult) -> int:
        return sum(1 for st in res.steps if st["tool"] not in ("first_look", "(trim answer)", "(code check)"))

    def _support(self, res: AgentResult, ans: str, first_boxes=None):
        """How many of the three sources give ``ans``: (count, first look, reader, OCR, OCR box)."""
        if not ans:
            return 0, False, False, False, None
        look = self._matches(res.first_look, ans)
        reader = any(self._matches(r, ans) for r in res.readings)
        ocr_box = next((tuple(b.box) for b in (first_boxes or [])
                        if b.date_like and self._matches(b.text, ans)), None)
        if ocr_box is None:      # else a matching box read on another view, already in photo pixels
            ocr_box = next((box for text, box in zip(res.ocr_seen, res.ocr_seen_boxes)
                            if self._matches(text, ans)), None)
        ocr = ocr_box is not None or any(self._matches(o, ans) for o in res.ocr_dates)
        return look + reader + ocr, look, reader, ocr, ocr_box

    def _finish(self, res: AgentResult, view: View, full: View, focus_box, first_boxes=None) -> None:
        """Work out, in code, how well the answer is supported and where the date is."""
        ans = res.answer
        _, look_agrees, reader_agrees, ocr_agrees, ocr_box = self._support(res, ans, first_boxes)
        parses = parse_printed_date(ans, self.reference).status in (STATUS_OK, STATUS_AMBIGUOUS)
        res.support = {"first_look_agrees": look_agrees, "reader_agrees": reader_agrees,
                       "ocr_agrees": ocr_agrees, "parses_as_date": parses}
        # Confident only when the answer is a date and at least two of the three sources give it.
        res.confident = parses and (look_agrees + reader_agrees + ocr_agrees) >= 2
        if focus_box is not None and (reader_agrees or ocr_box is None):
            res.date_box = focus_box
        elif ocr_box is not None:
            res.date_box = tuple(int(v) for v in ocr_box)
        elif view is not full:
            res.date_box = view.extent_in_original()

    @staticmethod
    def save_trace(res: AgentResult, path: Path, extra: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**(extra or {}), **res.as_dict()}, indent=1, ensure_ascii=False),
                        encoding="utf-8")
