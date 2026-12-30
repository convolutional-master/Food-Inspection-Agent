"""Spoilage evaluation data: which photos, and their ground truth.

Three kinds of item:
  goldendot  halved apples with pixel masks (food surface and spoiled area)
  lemon      lemons with polygon masks for mould and gangrene (spoiled area only)
  fruit      whole fruit with only a fresh/rotten label (no mask)
"""
from __future__ import annotations

import csv
import json
import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import config

GOLDENDOT = config.DATASETS / "ss_goldendot"
LEMON = config.DATASETS / "lemon_quality" / "lemon-dataset"
FRUITVISION = config.DATASETS / "fruitvision" / "Fruits Original"
FRESH_ROTTEN = config.DATASETS / "fresh_rotten_fruits" / "Original Image"
SETS_FILE = config.RESULTS / "spoilage_sets.json"

GOLDENDOT_SPOILED = (1, 3, 5)        # black_mold, rotten, white_mold
GOLDENDOT_FOOD = (1, 2, 3, 4, 5)     # ... plus healthy and seed
LEMON_SPOILED = ("mould", "gangrene")
LANDMARKS = (0, 5, 10, 15, 19)


# ---- building the sets -----------------------------------------------------------------
def _goldendot_frames() -> dict[str, list[tuple[int, str]]]:
    apples: dict[str, list[tuple[int, str]]] = {}
    with open(GOLDENDOT / "list_attr_apples.txt", encoding="utf-8") as fh:
        for row in list(csv.reader(fh, delimiter=" "))[1:]:
            apples.setdefault(row[1], []).append((int(row[2]), row[0].replace(".jpg", "")))
    return apples


@lru_cache(maxsize=1)
def _lemon_coco() -> dict:
    with open(LEMON / "annotations" / "instances_default.json", encoding="utf-8") as fh:
        coco = json.load(fh)
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    per_image: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        per_image.setdefault(a["image_id"], []).append({"cat": cats[a["category_id"]],
                                                        "seg": a["segmentation"]})
    return {"images": {im["id"]: im for im in coco["images"]}, "anns": per_image}


def build_sets(seed: int = 0) -> dict:
    """Draw the development and test sets once. Development items are for choosing settings;
    test items are only for the final numbers. Apples are split by apple, never by frame."""
    rng = random.Random(seed)
    sets = {"seed": seed, "dev": [], "test": []}

    apples = _goldendot_frames()
    ids = sorted(apples, key=int)
    rng.shuffle(ids)
    for split, chosen in (("dev", ids[:12]), ("test", ids[12:48])):
        for apple in chosen:
            for landmark, stem in sorted(apples[apple]):
                if landmark in LANDMARKS:
                    sets[split].append({"kind": "goldendot", "id": stem, "apple": apple,
                                        "landmark": landmark})

    coco = _lemon_coco()
    mould, gangrene, clean = [], [], []
    for image_id, im in coco["images"].items():
        cats = {a["cat"] for a in coco["anns"].get(image_id, [])}
        if "mould" in cats:
            mould.append(image_id)
        elif "gangrene" in cats:
            gangrene.append(image_id)
        elif "illness" not in cats:
            clean.append(image_id)
    for group, name, n_dev, n_test in ((mould, "mould", 30, 80), (gangrene, "gangrene", 15, 40),
                                       (clean, "clean", 30, 80)):
        group = sorted(group)
        rng.shuffle(group)
        for split, chosen in (("dev", group[:n_dev]), ("test", group[n_dev:n_dev + n_test])):
            sets[split] += [{"kind": "lemon", "id": i, "group": name} for i in chosen]

    # Whole fruit with folder labels only: 5 fruits x 2 sources.
    folders = []
    for fruit in ("Apple", "Banana", "Grape", "Mango", "Orange"):
        folders.append((FRUITVISION / fruit / "Fresh", False, f"fruitvision/{fruit}"))
        folders.append((FRUITVISION / fruit / "Rotten", True, f"fruitvision/{fruit}"))
    for fruit in ("Apple", "Banana", "Grape", "Guava", "Jujube", "Orange", "Pomegranate", "Strawberry"):
        folders.append((FRESH_ROTTEN / f"Fresh{fruit}", False, f"fresh_rotten/{fruit}"))
        folders.append((FRESH_ROTTEN / f"Rotten{fruit}", True, f"fresh_rotten/{fruit}"))
    for folder, spoiled, group in folders:
        files = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        rng.shuffle(files)
        for split, chosen in (("dev", files[:3]), ("test", files[3:11])):
            sets[split] += [{"kind": "fruit", "id": (folder / f).relative_to(config.DATASETS).as_posix(),
                             "spoiled": spoiled, "group": group} for f in chosen]
    return sets


def load_sets() -> dict:
    if SETS_FILE.exists():
        return json.loads(SETS_FILE.read_text(encoding="utf-8"))
    sets = build_sets()
    SETS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETS_FILE.write_text(json.dumps(sets, indent=1), encoding="utf-8")
    return sets


# ---- loading one item ------------------------------------------------------------------
def load_item(item: dict) -> dict:
    """Return {"image", "spoiled" (bool), "spoil_mask" or None, "food_mask" or None}."""
    kind = item["kind"]
    if kind == "goldendot":
        image = Image.open(GOLDENDOT / "imgsFine" / "leftImg8bit" / "default" /
                           f"{item['id']}_leftImg8bit.jpg").convert("RGB")
        labels = np.array(Image.open(GOLDENDOT / "gtFine" / "default" / f"{item['id']}_gtFine_labelIds.png"))
        spoil = np.isin(labels, GOLDENDOT_SPOILED)
        food = np.isin(labels, GOLDENDOT_FOOD)
        return {"image": image, "spoiled": bool(spoil.any()), "spoil_mask": spoil, "food_mask": food}
    if kind == "lemon":
        coco = _lemon_coco()
        im = coco["images"][item["id"]]
        image = Image.open(LEMON / im["file_name"]).convert("RGB")
        mask = np.zeros((im["height"], im["width"]), dtype=np.uint8)
        for a in coco["anns"].get(item["id"], []):
            if a["cat"] in LEMON_SPOILED:
                for poly in a["seg"]:
                    pts = np.array(poly, dtype=np.float32).reshape(-1, 2).round().astype(np.int32)
                    cv2.fillPoly(mask, [pts], 1)
        return {"image": image, "spoiled": bool(mask.any()), "spoil_mask": mask.astype(bool),
                "food_mask": None}
    if kind == "fruit":
        image = Image.open(config.DATASETS / Path(item["id"])).convert("RGB")
        return {"image": image, "spoiled": bool(item["spoiled"]), "spoil_mask": None, "food_mask": None}
    raise ValueError(f"unknown kind {kind!r}")


def item_path(item: dict) -> Path:
    """Where the photo of an item is on disk."""
    kind = item["kind"]
    if kind == "goldendot":
        return GOLDENDOT / "imgsFine" / "leftImg8bit" / "default" / f"{item['id']}_leftImg8bit.jpg"
    if kind == "lemon":
        return LEMON / _lemon_coco()["images"][item["id"]]["file_name"]
    if kind == "fruit":
        return config.DATASETS / Path(item["id"])
    raise ValueError(f"unknown kind {kind!r}")
