"""A view is the image the agent is currently looking at, plus how it was made from the photo.

Keeping the list of operations lets a box found in a zoomed, rotated view be drawn back on the
original photo.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image

from . import image_ops


@dataclass
class View:
    image: Image.Image
    ops: list[tuple] = field(default_factory=list)   # oldest first
    label: str = "full photo"

    @property
    def size(self) -> tuple[int, int]:
        return self.image.size

    # ---- operations: each returns a new view ------------------------------------------
    def crop(self, box, margin: float = 1.0, by: str = "long", label: str = "") -> "View":
        img, used = image_ops.crop(self.image, box, margin, by)
        return View(img, self.ops + [("crop", used[0], used[1])], label or "zoomed view")

    def rotate(self, degrees: int) -> "View":
        degrees = int(degrees) % 360
        img = image_ops.rotate(self.image, degrees)
        w, h = self.image.size
        return View(img, self.ops + [("rotate", degrees, w, h)], f"{self.label}, rotated {degrees}")

    def enhance(self, mode: str) -> "View":
        img = image_ops.enhance(self.image, mode)
        ops = list(self.ops)
        if img.size != self.image.size:
            ops.append(("scale", img.width / self.image.width, img.height / self.image.height))
        return View(img, ops, f"{self.label}, {mode}")

    # ---- mapping back to the original photo -------------------------------------------
    def to_original(self, box) -> tuple[int, int, int, int]:
        """Map a box in this view's pixels to the original photo's pixels."""
        x1, y1, x2, y2 = (float(v) for v in box)
        pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        for op in reversed(self.ops):
            kind = op[0]
            if kind == "scale":
                pts = [(x / op[1], y / op[2]) for x, y in pts]
            elif kind == "crop":
                pts = [(x + op[1], y + op[2]) for x, y in pts]
            elif kind == "rotate":
                _, deg, w, h = op          # w, h: size before the rotation
                if deg == 90:              # forward: (x, y) -> (h - y, x)
                    pts = [(y, h - x) for x, y in pts]
                elif deg == 180:           # forward: (x, y) -> (w - x, h - y)
                    pts = [(w - x, h - y) for x, y in pts]
                elif deg == 270:           # forward: (x, y) -> (y, w - x)
                    pts = [(w - y, x) for x, y in pts]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))

    def extent_in_original(self) -> tuple[int, int, int, int]:
        return self.to_original((0, 0, self.image.width, self.image.height))


REGIONS = {
    # name: (x1, y1, x2, y2) as fractions of the view; neighbouring regions overlap
    "top-left": (0.0, 0.0, 0.55, 0.55), "top": (0.2, 0.0, 0.8, 0.55), "top-right": (0.45, 0.0, 1.0, 0.55),
    "left": (0.0, 0.2, 0.55, 0.8), "center": (0.2, 0.2, 0.8, 0.8), "right": (0.45, 0.2, 1.0, 0.8),
    "bottom-left": (0.0, 0.45, 0.55, 1.0), "bottom": (0.2, 0.45, 0.8, 1.0),
    "bottom-right": (0.45, 0.45, 1.0, 1.0),
}


def region_box(view: View, name: str) -> tuple[int, int, int, int]:
    fx1, fy1, fx2, fy2 = REGIONS[name]
    w, h = view.size
    return int(fx1 * w), int(fy1 * h), int(fx2 * w), int(fy2 * h)
