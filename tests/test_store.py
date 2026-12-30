import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from food_agent import store


def fake_report(verdict="in date"):
    """Just enough of inspector.Report for the store."""
    body = {"verdict": verdict, "reasons": ["The printed date 2027-08-03 has not passed."],
            "date": "2027-08-03", "limits": "limits text", "summary": "", "date_read": "2027.08.03",
            "date_confident": True, "spoilage_checked": True, "spoiled_share": 0.0, "notes": []}
    date_part = SimpleNamespace(first_look="2027.08.03", ended="answer", steps=[{"seconds": 1.5}])
    return SimpleNamespace(as_dict=lambda: dict(body), date=date_part,
                           label_marked=Image.new("RGB", (40, 30), "white"), food_marked=None)


class Store(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = store.INSPECTIONS
        store.INSPECTIONS = Path(self.tmp.name) / "inspections"

    def tearDown(self):
        store.INSPECTIONS = self.old
        self.tmp.cleanup()

    def save(self, **kw):
        return store.save_inspection(fake_report(**kw), Image.new("RGB", (4000, 3000), "red"),
                                     Image.new("RGB", (64, 64), "green"), date(2026, 12, 30),
                                     {"label_name": "a.jpg"})

    def test_save_writes_report_and_photos(self):
        rec = self.save()
        folder = store.INSPECTIONS / rec["id"]
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         ["food.jpg", "label.jpg", "label_marked.jpg", "report.json"])
        on_disk = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["verdict"], "in date")
        self.assertEqual(on_disk["compared_with"], "2026-12-30")
        self.assertEqual(on_disk["meta"], {"label_name": "a.jpg"})
        self.assertNotIn("food_marked", on_disk["files"])

    def test_large_photos_are_shrunk(self):
        rec = self.save()
        with Image.open(store.INSPECTIONS / rec["id"] / "label.jpg") as im:
            self.assertLessEqual(max(im.size), 2000)

    def test_load_and_list(self):
        a, b = self.save(), self.save(verdict="expired")
        self.assertEqual(store.load_inspection(a["id"])["verdict"], "in date")
        listed = store.list_inspections()
        self.assertEqual({r["id"] for r in listed}, {a["id"], b["id"]})
        self.assertEqual({r["verdict"] for r in listed}, {"in date", "expired"})

    def test_delete(self):
        rec = self.save()
        self.assertTrue(store.delete_inspection(rec["id"]))
        self.assertIsNone(store.load_inspection(rec["id"]))
        self.assertFalse(store.delete_inspection(rec["id"]))

    def test_ids_that_are_not_ids_are_refused(self):
        self.save()
        for bad in ("..", "../x", "..\\..\\x", "", "20261230-101010-zzzzzz", "a/b"):
            self.assertIsNone(store.load_inspection(bad))
            self.assertFalse(store.delete_inspection(bad))


if __name__ == "__main__":
    unittest.main()
