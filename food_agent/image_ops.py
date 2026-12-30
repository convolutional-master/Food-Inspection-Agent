"""Image operations the date agent can call: crop, rotate, enhance. No models here."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps

ENHANCE_MODES = ("contrast", "sharpen", "upscale", "invert", "gray")


def load_image(path) -> Image.Image:
    """Open a photo and apply its EXIF rotation, so pixels match what a person sees."""
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def clamp_box(box, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, x2 = sorted((max(0, min(width, x1)), max(0, min(width, x2))))
    y1, y2 = sorted((max(0, min(height, y1)), max(0, min(height, y2))))
    return x1, y1, x2, y2


def expand_box(box, width: int, height: int, margin: float = 1.0, by: str = "long",
               min_side: int = 48) -> tuple[int, int, int, int]:
    """Grow a box on every side and keep it inside the image.

    The pad is ``margin`` times the box's longer side (``by="long"``) or its height
    (``by="height"``). The default, 1.0 x the longer side, is how the crops that the LLaVA
    adapter was trained on were cut, so crops made here look like what it learned from.
    """
    x1, y1, x2, y2 = clamp_box(box, width, height)
    base = max(x2 - x1, y2 - y1) if by == "long" else (y2 - y1)
    pad = max(margin * base, (min_side - (y2 - y1)) / 2, (min_side - (x2 - x1)) / 2, 0)
    return clamp_box((x1 - pad, y1 - pad, x2 + pad, y2 + pad), width, height)


def crop(image: Image.Image, box, margin: float = 1.0,
         by: str = "long") -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Crop to ``box`` plus a margin. Returns the crop and the box actually used."""
    used = expand_box(box, image.width, image.height, margin, by)
    if used[2] - used[0] < 2 or used[3] - used[1] < 2:
        raise ValueError(f"The box {tuple(box)} is empty after clipping to the image.")
    return image.crop(used), used


def rotate(image: Image.Image, degrees: int) -> Image.Image:
    """Rotate clockwise by 90, 180 or 270 degrees."""
    degrees = int(degrees) % 360
    if degrees not in (90, 180, 270):
        raise ValueError("degrees must be 90, 180 or 270.")
    return image.rotate(-degrees, expand=True)


def enhance(image: Image.Image, mode: str) -> Image.Image:
    """Make faint or small print easier to read.

    contrast: local contrast stretch (CLAHE), for faint or embossed print
    sharpen : unsharp mask, for slightly blurred print
    upscale : enlarge so the short side is at least 256 px, for tiny crops
    invert  : swap light and dark, for light print on a dark background
    gray    : drop colour, for print on a busy coloured background
    """
    if mode not in ENHANCE_MODES:
        raise ValueError(f"mode must be one of {', '.join(ENHANCE_MODES)}.")
    arr = np.asarray(image.convert("RGB"))
    if mode == "contrast":
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        lab[..., 0] = clahe.apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    elif mode == "sharpen":
        blur = cv2.GaussianBlur(arr, (0, 0), sigmaX=2.0)
        out = cv2.addWeighted(arr, 1.6, blur, -0.6, 0)
    elif mode == "upscale":
        short = min(image.size)
        scale = min(4.0, max(1.0, 256 / max(1, short)))
        if scale <= 1.0:
            scale = 2.0 if max(image.size) * 2 <= 2048 else 1.0
        out = cv2.resize(arr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    elif mode == "invert":
        out = 255 - arr
    else:  # gray
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(out)


def box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0
