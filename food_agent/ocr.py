"""Find text with PP-OCRv5. Talks to ``ocr_worker.py``, which runs in the OCR environment."""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from . import config

_DATE_LIKE = re.compile(
    r"\d{2,4}\s*[./\-]\s*\d{1,2}(\s*[./\-]\s*\d{1,4})?"           # 2021.08.03, 05/2022, 11/11/21
    r"|\d{1,2}\s*[./\-]?\s*[A-Za-z]{3,9}\s*[./\-]?\s*\d{2,4}"      # 26 MAR 2021
    r"|[A-Za-z]{3,9}\s*[./\-]?\s*\d{1,2}\s*[./\-,]?\s*\d{2,4}"     # AUG 13 2021
    r"|\b\d{6}\b|\b\d{8}\b"                                        # 210803, 20210803
    r"|\d{2,4}\s+\d{1,2}\s+\d{1,4}"                                # 25 08 2023
)
_KEYWORDS = re.compile(
    r"exp|best\s*before|bb[e:]?\b|use\s*by|sell\s*by|consume|valid|venc|"
    r"유통기한|소비기한|까지|賞味期限|消費期限|保质期|有效期", re.IGNORECASE)


@dataclass
class TextBox:
    id: int
    text: str
    score: float
    box: tuple[int, int, int, int]     # x1, y1, x2, y2 (axis-aligned, around the quad)
    quad: list[list[float]]
    date_like: bool
    keyword: bool

    def brief(self) -> dict:
        d = {"id": self.id, "text": self.text, "box": list(self.box)}
        if self.date_like:
            d["looks_like_date"] = True
        if self.keyword:
            d["expiry_keyword"] = True
        return d


def looks_like_date(text: str) -> bool:
    return bool(_DATE_LIKE.search(text or ""))


class OcrEngine:
    """Starts the worker on first use and keeps it running."""

    def __init__(self, python=None, weights=None, use_cuda: bool = False):
        self.python = str(python or config.OCR_PYTHON)
        self.weights = str(weights or config.PPOCR_DIR)
        self.use_cuda = use_cuda
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._next_id = 0
        self._tmp = tempfile.TemporaryDirectory(prefix="food_agent_ocr_")

    def _start(self) -> None:
        worker = Path(__file__).with_name("ocr_worker.py")
        cmd = [self.python, "-u", str(worker), self.weights] + (["--cuda"] if self.use_cuda else [])
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        ready = self._read_line()
        if not ready.get("ready"):
            raise RuntimeError(f"OCR worker did not start: {ready}")

    def _read_line(self) -> dict:
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("OCR worker exited. Check config.OCR_PYTHON and config.PPOCR_DIR.")
            line = line.strip()
            if line.startswith("{"):       # skip any library chatter on stdout
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue

    def find_text(self, image: Image.Image | str | Path) -> tuple[list[TextBox], float]:
        """Return text boxes in reading order, and the OCR time in milliseconds."""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start()
            self._next_id += 1
            rid = self._next_id
            if isinstance(image, Image.Image):
                path = Path(self._tmp.name) / f"{rid}.png"
                image.convert("RGB").save(path)
            else:
                path = Path(image)
            self._proc.stdin.write(json.dumps({"id": rid, "image": str(path)}) + "\n")
            self._proc.stdin.flush()
            resp = self._read_line()
            if isinstance(image, Image.Image):
                path.unlink(missing_ok=True)
        if "error" in resp:
            raise RuntimeError(f"OCR failed: {resp['error']}")
        items = []
        for it in resp["items"]:
            xs = [p[0] for p in it["quad"]]
            ys = [p[1] for p in it["quad"]]
            items.append((min(ys), min(xs), it,
                          (int(min(xs)), int(min(ys)), int(max(xs) + 0.5), int(max(ys) + 0.5))))
        items.sort(key=lambda t: (t[0], t[1]))
        boxes = [TextBox(i + 1, it["text"], it["score"], box, it["quad"],
                         looks_like_date(it["text"]), bool(_KEYWORDS.search(it["text"])))
                 for i, (_, _, it, box) in enumerate(items)]
        return boxes, resp.get("ms", 0.0)

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
        self._proc = None
        self._tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
