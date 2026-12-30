"""The date agent's loop and its confirmation rule, with a scripted planner and fake tools.

No model is loaded: the planner replays a list of tool calls, OCR returns fixed boxes per view
size, and the reader returns fixed text.
"""
import unittest
from datetime import date

from PIL import Image

from food_agent.date_agent import DateAgent
from food_agent.ocr import TextBox, looks_like_date
from food_agent.ollama_client import Reply, ToolCall

TODAY = date(2026, 12, 30)
PHOTO = Image.new("RGB", (800, 600), "white")


def box(i, text, xyxy=(100, 100, 300, 140)):
    x1, y1, x2, y2 = xyxy
    return TextBox(i, text, 0.9, xyxy, [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], looks_like_date(text), False)


class Planner:
    """First call (no tools) is the first look; after that it replays the script."""

    def __init__(self, first_look, script):
        self.first_look, self.script = first_look, list(script)

    def chat(self, messages, tools=None, **kw):
        if tools is None:
            return Reply(self.first_look, [], {"role": "assistant", "content": self.first_look}, 0, 0, 0.0)
        if not self.script:
            return Reply("", [], {"role": "assistant", "content": ""}, 0, 0, 0.0)
        name, args = self.script.pop(0)
        return Reply("", [ToolCall(name, args)], {"role": "assistant", "content": ""}, 0, 0, 0.0)


class Ocr:
    """Returns the boxes for the whole photo first, then the boxes for any other view."""

    def __init__(self, full, other=()):
        self.full, self.other = list(full), list(other)

    def find_text(self, image):
        return (self.full if image.size == PHOTO.size else self.other), 1.0


class Reader:
    def __init__(self, *texts):
        self.texts = list(texts)

    def read_one(self, image):
        return self.texts.pop(0) if self.texts else ""


def run(first_look, script, ocr, reader=Reader(), max_steps=8):
    agent = DateAgent(Planner(first_look, script), ocr, reader, max_steps=max_steps, reference=TODAY)
    return agent.run(PHOTO)


class Confirmation(unittest.TestCase):
    def test_first_look_and_whole_photo_ocr_agree(self):
        res = run("2027.08.03", [("find_text", {}), ("answer", {"date_text": "2027.08.03"})],
                  Ocr([box(1, "BEST BEFORE"), box(2, "2027.08.03", (400, 300, 560, 330))]))
        self.assertEqual(res.answer, "2027.08.03")
        self.assertTrue(res.confident)
        self.assertEqual(res.date_box, (400, 300, 560, 330))
        self.assertEqual(res.support, {"first_look_agrees": True, "reader_agrees": False,
                                       "ocr_agrees": True, "parses_as_date": True})

    def test_ocr_on_a_rotated_view_counts(self):
        # Whole-photo OCR sees no date; after a rotation it reads one that matches the first look.
        res = run("2021.08.21",
                  [("find_text", {}), ("rotate", {"degrees": 90}), ("find_text", {}),
                   ("answer", {"date_text": "2021.08.21"})],
                  Ocr([box(1, "LOT 77")], other=[box(1, "2021.08.21", (50, 60, 200, 90))]))
        self.assertTrue(res.support["ocr_agrees"])
        self.assertTrue(res.confident)
        self.assertEqual(res.ocr_seen, ["2021.08.21"])
        x1, y1, x2, y2 = res.date_box                    # mapped back into the 800 x 600 photo
        self.assertTrue(0 <= x1 < x2 <= 800 and 0 <= y1 < y2 <= 600)

    def test_one_source_alone_is_not_confirmed(self):
        res = run("2027.08.03", [("find_text", {}), ("answer", {"date_text": "2027.08.03"})],
                  Ocr([box(1, "LOT 77")]))
        self.assertEqual(res.answer, "2027.08.03")
        self.assertFalse(res.confident)

    def test_text_that_is_not_a_date_is_never_confirmed(self):
        res = run("LOT 77", [("find_text", {}), ("answer", {"date_text": "LOT 77"})], Ocr([box(1, "LOT 77")]))
        self.assertFalse(res.confident)


class CodeDecides(unittest.TestCase):
    def test_a_lone_crop_reading_does_not_override_the_first_look(self):
        # The pattern behind every miss on the 50 test photos: first look right, crop reading wrong.
        res = run("2021 09 13",
                  [("find_text", {}), ("zoom", {"text_id": 1}), ("read_date", {}),
                   ("answer", {"date_text": "2021 09 11"})],
                  Ocr([box(1, "2021")]), Reader("2021 09 11"))
        self.assertEqual(res.answer, "2021 09 13")
        self.assertFalse(res.confident)
        self.assertIn("(code check)", [s["tool"] for s in res.steps])

    def test_two_tools_that_agree_beat_the_first_look(self):
        res = run("2027.08.08",
                  [("find_text", {}), ("zoom", {"text_id": 1}), ("read_date", {}),
                   ("answer", {"date_text": "2027.08.03"})],
                  Ocr([box(1, "2027.08.03")]), Reader("2027.08.03"))
        self.assertEqual(res.answer, "2027.08.03")
        self.assertTrue(res.confident)
        self.assertNotIn("(code check)", [s["tool"] for s in res.steps])

    def test_a_copied_keyword_is_trimmed(self):
        res = run("05/2027", [("find_text", {}), ("answer", {"date_text": "EXP 05/2027"})],
                  Ocr([box(1, "EXP 05/2027")]))
        self.assertEqual(res.answer, "05/2027")
        self.assertTrue(res.confident)

    def test_running_out_of_steps_falls_back_to_the_best_supported_reading(self):
        res = run("2027.08.03", [("find_text", {})] * 5, Ocr([box(1, "2027.08.03")]), max_steps=3)
        self.assertEqual(res.ended, "step_limit")
        self.assertEqual(res.answer, "2027.08.03")
        self.assertTrue(res.confident)

    def test_nothing_readable_gives_an_empty_unconfirmed_answer(self):
        res = run("", [("find_text", {}), ("answer", {"date_text": ""})], Ocr([box(1, "LOT 77")]))
        self.assertEqual(res.answer, "")
        self.assertFalse(res.confident)

    def test_a_bad_tool_call_is_reported_and_the_loop_goes_on(self):
        res = run("2027.08.03",
                  [("zoom", {"text_id": 9}), ("find_text", {}), ("answer", {"date_text": "2027.08.03"})],
                  Ocr([box(1, "2027.08.03")]))
        self.assertIn("error", res.steps[1]["result"])
        self.assertEqual(res.answer, "2027.08.03")
        self.assertTrue(res.confident)


if __name__ == "__main__":
    unittest.main()
