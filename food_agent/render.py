"""Draw findings on a photo: a box around the date, shading over spoiled areas."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RED = (220, 38, 38)
BLUE = (37, 99, 235)
GREEN = (22, 163, 74)
WHITE = (255, 255, 255)


def _font(size: int):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def shade(image: Image.Image, mask: np.ndarray, color=RED, alpha: float = 0.45,
          outline: bool = True) -> Image.Image:
    """Tint the masked pixels and trace the mask's edge."""
    arr = np.asarray(image.convert("RGB")).copy()
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != arr.shape[:2]:
        mask = np.asarray(Image.fromarray(mask).resize((arr.shape[1], arr.shape[0]), Image.NEAREST))
    if mask.any():
        arr[mask] = (arr[mask] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
        if outline:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(arr, contours, -1, color, max(2, round(max(arr.shape[:2]) / 400)))
    return Image.fromarray(arr)


def outline(image: Image.Image, mask: np.ndarray, color=GREEN) -> Image.Image:
    """Trace a mask's edge without tinting."""
    arr = np.asarray(image.convert("RGB")).copy()
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != arr.shape[:2]:
        mask = np.asarray(Image.fromarray(mask).resize((arr.shape[1], arr.shape[0]), Image.NEAREST))
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(arr, contours, -1, color, max(2, round(max(arr.shape[:2]) / 400)))
    return Image.fromarray(arr)


def draw_box(image: Image.Image, box, label: str = "", color=BLUE) -> Image.Image:
    """Draw a labelled box. The label sits above the box, or inside it at the top edge."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    width = max(3, round(max(out.size) / 300))
    x1, y1, x2, y2 = (int(v) for v in box)
    draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
    if label:
        font = _font(max(14, round(max(out.size) / 45)))
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        tw, th = right - left, bottom - top
        pad = max(3, th // 4)
        ty = y1 - th - 2 * pad if y1 - th - 2 * pad >= 0 else y1
        tx = max(0, min(x1, out.width - tw - 2 * pad))
        draw.rectangle((tx, ty, tx + tw + 2 * pad, ty + th + 2 * pad), fill=color)
        draw.text((tx + pad, ty + pad - top), label, fill=WHITE, font=font)
    return out


def mark_up(image: Image.Image, date_box=None, date_text: str = "", spoil_mask=None,
            food_mask=None) -> Image.Image:
    """The picture shown in the report."""
    out = image.convert("RGB")
    if food_mask is not None:
        out = outline(out, food_mask, GREEN)
    if spoil_mask is not None:
        out = shade(out, spoil_mask, RED)
    if date_box is not None:
        out = draw_box(out, date_box, date_text or "date", BLUE)
    return out
