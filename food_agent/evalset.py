"""The fixed set of test photos used to compare the date methods."""
from __future__ import annotations

import json
import random

from . import config


def load_test_photos() -> list[dict]:
    """One entry per test photo: {"source", "answer", "full": row, "crop": row}."""
    photos: dict[str, dict] = {}
    with open(config.EXPIRY_TEST_JSONL, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            entry = photos.setdefault(row["source"], {"source": row["source"], "answer": row["answer"]})
            entry[row["view"]] = row
    return [p for p in photos.values() if "full" in p and "crop" in p]


def date_sample() -> list[dict]:
    """The same 50 photos every time: drawn once with a fixed seed and saved to results/."""
    photos = {p["source"]: p for p in load_test_photos()}
    if config.DATE_SAMPLE_FILE.exists():
        names = json.loads(config.DATE_SAMPLE_FILE.read_text(encoding="utf-8"))["sources"]
    else:
        rng = random.Random(config.DATE_SAMPLE_SEED)
        names = sorted(rng.sample(sorted(photos), config.DATE_SAMPLE_SIZE))
        config.DATE_SAMPLE_FILE.parent.mkdir(parents=True, exist_ok=True)
        config.DATE_SAMPLE_FILE.write_text(json.dumps(
            {"seed": config.DATE_SAMPLE_SEED, "drawn_from": len(photos), "sources": names}, indent=1),
            encoding="utf-8")
    return [photos[n] for n in names]


def fresh_sample(n: int = 100, seed: int = 1) -> list[dict]:
    """Test photos outside the fixed 50, for a check on photos never looked at while building.

    Drawn once with a fixed seed and saved, like the 50.
    """
    photos = {p["source"]: p for p in load_test_photos()}
    path = config.RESULTS / "date_sample_fresh.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["n"] == n and saved["seed"] == seed:
            return [photos[s] for s in saved["sources"]]
    used = {p["source"] for p in date_sample()}
    rng = random.Random(seed)
    names = sorted(rng.sample(sorted(set(photos) - used), n))
    path.write_text(json.dumps({"seed": seed, "n": n, "excludes": "the fixed 50 in date_sample_50.json",
                                "sources": names}, indent=1), encoding="utf-8")
    return [photos[s] for s in names]
