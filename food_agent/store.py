"""Keep every inspection on disk: the photos, the marked-up photos and the full report.

    results/inspections/<id>/
        report.json        verdict, reasons, date reading, agent steps, spoilage numbers, timings
        label.jpg          the label photo as uploaded (re-encoded)
        food.jpg           the food photo as uploaded, if one was given
        label_marked.jpg   the label photo with the date box drawn
        food_marked.jpg    the food photo with the food outline and spoiled areas, if checked
"""
from __future__ import annotations

import json
import re
import secrets
from datetime import date, datetime
from pathlib import Path

from PIL import Image

from . import config

INSPECTIONS = config.RESULTS / "inspections"
_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")
_MAX_SIDE = 2000


def _save(image: Image.Image, path: Path) -> None:
    image = image.convert("RGB")
    if max(image.size) > _MAX_SIDE:
        image.thumbnail((_MAX_SIDE, _MAX_SIDE))
    image.save(path, quality=90)


def save_inspection(report, label_photo: Image.Image | None, food_photo: Image.Image | None,
                    today: date, meta: dict | None = None) -> dict:
    """Write one inspection to disk and return its record."""
    now = datetime.now()
    inspection_id = f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
    folder = INSPECTIONS / inspection_id
    folder.mkdir(parents=True, exist_ok=False)

    files = {}
    for name, image in (("label", label_photo), ("food", food_photo),
                        ("label_marked", report.label_marked), ("food_marked", report.food_marked)):
        if image is not None:
            _save(image, folder / f"{name}.jpg")
            files[name] = f"{name}.jpg"

    record = {
        "id": inspection_id,
        "created": now.isoformat(timespec="seconds"),
        "compared_with": today.isoformat(),
        "files": files,
        **report.as_dict(),
        "date_first_look": report.date.first_look if report.date else None,
        "date_ended": report.date.ended if report.date else None,
        "date_step_seconds": [st.get("seconds") for st in report.date.steps] if report.date else None,
        "meta": meta or {},
    }
    (folder / "report.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return record


def load_inspection(inspection_id: str) -> dict | None:
    if not _ID.match(inspection_id):
        return None
    path = INSPECTIONS / inspection_id / "report.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def list_inspections(limit: int = 200) -> list[dict]:
    """Newest first. A short record per inspection, for the history view."""
    if not INSPECTIONS.exists():
        return []
    out = []
    for folder in sorted((p for p in INSPECTIONS.iterdir() if _ID.match(p.name)), reverse=True)[:limit]:
        path = folder / "report.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        out.append({k: r.get(k) for k in ("id", "created", "verdict", "date_read", "date", "date_confident",
                                          "spoilage_checked", "spoiled_share", "spoilage_seen",
                                          "second_look_says_spoiled", "files", "meta",
                                          "compared_with")})
    return out


def delete_inspection(inspection_id: str) -> bool:
    if not _ID.match(inspection_id):
        return False
    folder = INSPECTIONS / inspection_id
    if not folder.is_dir():
        return False
    for f in folder.iterdir():
        f.unlink()
    folder.rmdir()
    return True
