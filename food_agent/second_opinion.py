"""A yes/no second opinion on visible spoilage from the planner (Qwen3-VL).

Grounding DINO + SAM draw where spoilage might be, but they also box harmless marks on clean
food. The planner is asked one plain question about the whole photo. How its answer is used is
set by config.SPOILAGE_FLAG_RULE; by default it decides whether spoilage counts as seen, and the
outlines show where.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from PIL import Image

from .ollama_client import OllamaClient, image_to_b64

QUESTION = (
    "Look at the food in this photo. Is there visible mould or rot on it?\n"
    "Mould looks like fuzzy or powdery white, green, blue or black patches. Rot looks like soft, "
    "sunken, wrinkled, dark or wet areas.\n"
    "These are NOT spoilage: natural colour, natural marks and speckles, seeds, stems, a clean cut "
    "surface, shadows, reflections, stickers.\n"
    'Answer with JSON only: {"spoilage_visible": true or false, "what": "a few words on what you see"}'
)
SCHEMA = {"type": "object",
          "properties": {"spoilage_visible": {"type": "boolean"}, "what": {"type": "string"}},
          "required": ["spoilage_visible", "what"]}


@dataclass
class Opinion:
    spoilage_visible: bool | None      # None when the planner gave no usable answer
    what: str = ""
    seconds: float = 0.0


def ask(planner: OllamaClient, image: Image.Image, max_side: int = 1024) -> Opinion:
    try:
        reply = planner.chat([{"role": "user", "content": QUESTION,
                               "images": [image_to_b64(image, max_side)]}],
                             num_predict=80, fmt=SCHEMA)
        data = json.loads(reply.content)
        return Opinion(bool(data["spoilage_visible"]), str(data.get("what", ""))[:160], reply.seconds)
    except Exception as exc:
        return Opinion(None, f"no answer ({type(exc).__name__})")
