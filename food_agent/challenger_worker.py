"""Standalone InternVL3.5-4B worker. Run with the base Anaconda python, not vlm-env:

    python challenger_worker.py <model_dir>

It imports nothing from this project. It prints {"ready": true}, then answers one JSON line per
request on stdin:  {"id": 1, "image": "path", "prompt": "...", "max_new_tokens": 48}
with:              {"id": 1, "text": "...", "seconds": 1.2}

The model needs about 9.5 GB of GPU memory, so it cannot be loaded next to Qwen3-VL and LLaVA
on a 16 GB card. The tiling below follows the model card's dynamic preprocessing.
"""
from __future__ import annotations

import json
import sys
import time


def tiles(image, image_size: int = 448, max_tiles: int = 12):
    import torch
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode

    transform = T.Compose([
        T.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    width, height = image.size
    aspect = width / height
    ratios = sorted({(i, j) for n in range(1, max_tiles + 1) for i in range(1, n + 1)
                     for j in range(1, n + 1) if 1 <= i * j <= max_tiles}, key=lambda r: r[0] * r[1])
    best = min(ratios, key=lambda r: (abs(aspect - r[0] / r[1]),
                                      0 if width * height > 0.5 * image_size * image_size * r[0] * r[1] else 1))
    resized = image.resize((image_size * best[0], image_size * best[1]))
    out = []
    for n in range(best[0] * best[1]):
        left, top = (n % best[0]) * image_size, (n // best[0]) * image_size
        out.append(resized.crop((left, top, left + image_size, top + image_size)))
    if len(out) != 1:
        out.append(image.resize((image_size, image_size)))
    return torch.stack([transform(t) for t in out])


def main() -> None:
    model_dir = sys.argv[1]
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(model_dir, local_files_only=True, low_cpu_mem_usage=True,
                                      trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=False,
                                              local_files_only=True)
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        try:
            image = ImageOps.exif_transpose(Image.open(req["image"])).convert("RGB")
            pixels = tiles(image, max_tiles=int(req.get("max_tiles", 12))).to("cuda", torch.bfloat16)
            t0 = time.time()
            with torch.inference_mode():
                text = model.chat(tokenizer, pixels, "<image>\n" + req["prompt"],
                                  dict(max_new_tokens=int(req.get("max_new_tokens", 48)), do_sample=False))
            out = {"id": req.get("id"), "text": str(text).strip(), "seconds": round(time.time() - t0, 2)}
        except Exception as exc:
            out = {"id": req.get("id"), "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
