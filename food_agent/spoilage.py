"""Visible spoilage: Grounding DINO boxes, SAM masks, spoiled share of the food surface.

Zero-shot: no training. Grounding DINO is asked twice, once for the food and once for spoiled
areas. SAM turns each box into a mask. The spoiled share is the spoiled mask divided by the food
mask.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

from . import config

FOOD_PROMPT = "fruit. food."
# Chosen on the development photos (scripts/04_spoilage_sweep.py): the best outline overlap of
# nine prompts, six thresholds and five box-size limits.
SPOIL_PROMPT = "brown spot. black spot. white fuzz."


@dataclass
class Detection:
    box: tuple[float, float, float, float]
    score: float
    label: str

    @property
    def area(self) -> float:
        return max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1])


@dataclass
class SpoilageSettings:
    food_prompt: str = FOOD_PROMPT
    spoil_prompt: str = SPOIL_PROMPT
    food_threshold: float = 0.30
    spoil_threshold: float = 0.18
    text_threshold: float = 0.25
    # A spoiled-area box is dropped when it covers more than this share of the food box. Above 1
    # nothing is dropped: on the development photos, keeping whole-fruit boxes gave the best
    # overlap, because a badly spoiled fruit is spoiled all over.
    max_box_share_of_food: float = 1.01
    # ... and when less than this share of the box lies on the food.
    min_box_on_food: float = 0.5
    max_spoil_boxes: int = 12
    max_side: int = 1024            # photos are shrunk to this before detection


@dataclass
class SpoilageResult:
    food_found: bool
    spoiled_fraction: float = 0.0
    food_mask: np.ndarray | None = None       # bool, H x W of the original photo
    spoil_mask: np.ndarray | None = None
    food_boxes: list[Detection] = field(default_factory=list)
    spoil_boxes: list[Detection] = field(default_factory=list)      # kept
    dropped_boxes: list[tuple[Detection, str]] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def regions(self) -> int:
        return len(self.spoil_boxes)


def _box_inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


class SpoilageDetector:
    def __init__(self, device: str = "cpu", gdino_dir=None, sam_dir=None):
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel,
                                  SamProcessor)
        self.device = torch.device(device)
        gdino_dir = str(gdino_dir or config.GDINO_DIR)
        sam_dir = str(sam_dir or config.SAM_DIR)
        self.det_processor = AutoProcessor.from_pretrained(gdino_dir, local_files_only=True)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            gdino_dir, local_files_only=True, use_kernels=False).to(self.device).eval()
        self.sam_processor = SamProcessor.from_pretrained(sam_dir, local_files_only=True)
        self.sam = SamModel.from_pretrained(sam_dir, local_files_only=True,
                                            use_kernels=False).to(self.device).eval()

    # ---- pieces -----------------------------------------------------------------------
    @torch.inference_mode()
    def detect(self, image: Image.Image, prompt: str, threshold: float,
               text_threshold: float = 0.25) -> list[Detection]:
        prompt = prompt.strip().lower()
        if not prompt.endswith("."):
            prompt += "."
        inputs = self.det_processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        outputs = self.detector(**inputs)
        found = self.det_processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=threshold, text_threshold=text_threshold,
            target_sizes=[(image.height, image.width)])[0]
        labels = found.get("text_labels", found.get("labels"))
        dets = [Detection(tuple(float(v) for v in box), float(score), str(label))
                for box, score, label in zip(found["boxes"].cpu().tolist(), found["scores"].cpu().tolist(), labels)]
        return sorted(dets, key=lambda d: -d.score)

    @torch.inference_mode()
    def embed(self, image: Image.Image) -> dict:
        """Run SAM's image encoder once; the result is reused for every box on this image."""
        inputs = self.sam_processor(images=image, return_tensors="pt").to(self.device)
        return {"embeddings": self.sam.get_image_embeddings(inputs["pixel_values"]),
                "original_sizes": inputs["original_sizes"],
                "reshaped_input_sizes": inputs["reshaped_input_sizes"], "image": image}

    @torch.inference_mode()
    def masks(self, emb: dict, boxes: list) -> np.ndarray:
        """One mask per box. Returns bool array N x H x W."""
        image = emb["image"]
        if not boxes:
            return np.zeros((0, image.height, image.width), dtype=bool)
        inputs = self.sam_processor(images=image, input_boxes=[[list(b) for b in boxes]],
                                    return_tensors="pt").to(self.device)
        out = self.sam(image_embeddings=emb["embeddings"], input_boxes=inputs["input_boxes"],
                       multimask_output=False)
        masks = self.sam_processor.image_processor.post_process_masks(
            out.pred_masks.cpu(), emb["original_sizes"].cpu(), emb["reshaped_input_sizes"].cpu())[0]
        return masks[:, 0].numpy().astype(bool)

    # ---- the whole step ---------------------------------------------------------------
    def analyse(self, image: Image.Image, settings: SpoilageSettings | None = None) -> SpoilageResult:
        s = settings or SpoilageSettings()
        t0 = time.time()
        original = image.convert("RGB")
        scale = min(1.0, s.max_side / max(original.size))
        work = original if scale == 1.0 else original.resize(
            (round(original.width * scale), round(original.height * scale)), Image.LANCZOS)

        food = self.detect(work, s.food_prompt, s.food_threshold, s.text_threshold)
        if not food:
            return SpoilageResult(False, seconds=time.time() - t0)
        emb = self.embed(work)
        food = food[:6]
        food_mask = self.masks(emb, [d.box for d in food]).any(axis=0)
        if not food_mask.any():
            return SpoilageResult(False, food_boxes=food, seconds=time.time() - t0)
        ys, xs = np.nonzero(food_mask)
        food_box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        food_box_area = (food_box[2] - food_box[0]) * (food_box[3] - food_box[1])

        kept, dropped = [], []
        for d in self.detect(work, s.spoil_prompt, s.spoil_threshold, s.text_threshold):
            if d.area <= 0:
                continue
            if _box_inter(d.box, food_box) / d.area < s.min_box_on_food:
                dropped.append((d, "off the food"))
            elif d.area / food_box_area > s.max_box_share_of_food:
                dropped.append((d, "covers the whole food"))
            elif len(kept) >= s.max_spoil_boxes:
                dropped.append((d, "over the box limit"))
            else:
                kept.append(d)

        spoil_mask = np.zeros_like(food_mask)
        if kept:
            spoil_mask = self.masks(emb, [d.box for d in kept]).any(axis=0) & food_mask
        fraction = float(spoil_mask.sum() / food_mask.sum())

        if scale != 1.0:   # back to the original photo's size
            size = original.size
            food_mask = np.asarray(Image.fromarray(food_mask).resize(size, Image.NEAREST))
            spoil_mask = np.asarray(Image.fromarray(spoil_mask).resize(size, Image.NEAREST))
            for group in (food, kept):
                for d in group:
                    d.box = tuple(v / scale for v in d.box)
            for d, _ in dropped:
                d.box = tuple(v / scale for v in d.box)
        return SpoilageResult(True, fraction, food_mask, spoil_mask, food, kept, dropped,
                              time.time() - t0)

    def unload(self) -> None:
        self.detector = self.sam = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def mask_iou(pred: np.ndarray, truth: np.ndarray) -> float:
    union = np.logical_or(pred, truth).sum()
    return float(np.logical_and(pred, truth).sum() / union) if union else 1.0
