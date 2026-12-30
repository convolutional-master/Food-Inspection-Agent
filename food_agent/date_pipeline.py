"""The fixed date pipeline: find text, pick the date box by rule, crop, read. No planning model."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from PIL import Image

from . import config
from .dates import STATUS_AMBIGUOUS, STATUS_OK, parse_printed_date
from .image_ops import crop
from .ocr import OcrEngine, TextBox


def pick_date_box(boxes: list[TextBox], reference: date | None = None) -> TextBox | None:
    """Choose the text box most likely to hold the expiry date.

    Rule: among boxes whose text parses as a date, take the one with the latest date (a label
    that prints both a production and an expiry date prints the expiry date later). Ties go to
    a box that also holds an expiry keyword, then to the higher OCR score.
    """
    best, best_key = None, None
    for b in boxes:
        if not b.date_like:
            continue
        parsed = parse_printed_date(b.text, reference)
        if parsed.status not in (STATUS_OK, STATUS_AMBIGUOUS):
            continue
        latest = max(it.last_good_day for it in parsed.interpretations)
        key = (latest, b.keyword, b.score)
        if best_key is None or key > best_key:
            best, best_key = b, key
    return best


@dataclass
class PipelineResult:
    pred: str                                  # the reading
    source: str                                # "crop" or "full" (fallback: no date box found)
    box: tuple[int, int, int, int] | None = None       # the text box chosen
    crop_box: tuple[int, int, int, int] | None = None  # the area shown to the reader
    ocr_text: str = ""                         # what OCR itself read in the chosen box
    n_boxes: int = 0
    ocr_ms: float = 0.0
    extra: dict = field(default_factory=dict)


def cached_find_text(ocr: OcrEngine, image_path, cache_dir: Path | None = None) -> tuple[list[TextBox], float]:
    """OCR a photo from disk, reusing a saved result when there is one (CPU OCR takes seconds)."""
    image_path = Path(image_path)
    cache = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / f"{image_path.parent.name}__{image_path.stem}.json"
        if cache.exists():
            data = json.loads(cache.read_text(encoding="utf-8"))
            return [TextBox(**{**b, "box": tuple(b["box"])}) for b in data["boxes"]], data["ms"]
    from .image_ops import load_image
    boxes, ms = ocr.find_text(load_image(image_path))
    if cache is not None:
        cache.write_text(json.dumps({"ms": ms, "boxes": [b.__dict__ for b in boxes]},
                                    ensure_ascii=False), encoding="utf-8")
    return boxes, ms


def run_fixed_pipeline(image: Image.Image, boxes: list[TextBox], reader, ocr_ms: float = 0.0,
                       reference: date | None = None) -> PipelineResult:
    """Detect -> crop -> read, with no decisions made by a model."""
    chosen = pick_date_box(boxes, reference)
    if chosen is None:
        return PipelineResult(reader.read_one(image), "full", n_boxes=len(boxes), ocr_ms=ocr_ms)
    view, used = crop(image, chosen.box)
    return PipelineResult(reader.read_one(view), "crop", chosen.box, used, chosen.text,
                          len(boxes), ocr_ms)


OCR_CACHE = config.RESULTS / "cache" / "ocr_full"
