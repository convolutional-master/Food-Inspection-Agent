"""Read a date from an image with LLaVA-1.5-7B and the v2 expiry-date adapter.

Loading, prompt, image padding and generation settings repeat the adapter's own evaluation
code (``QLoRA Expiry Dates v2/common.py``), so results are comparable with the recorded scores.
"""
from __future__ import annotations

import gc

import torch
from PIL import Image

from . import config


def pad_to_square(img: Image.Image, mean_rgb) -> Image.Image:
    """Pad to a square with the CLIP mean colour, as the adapter was trained."""
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    out = Image.new("RGB", (side, side), mean_rgb)
    out.paste(img, ((side - w) // 2, (side - h) // 2))
    return out


class LlavaDateReader:
    def __init__(self, adapter=None, base=None, device: str = "cuda:0"):
        from peft import PeftModel
        from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration

        base = str(base or config.LLAVA_BASE)
        adapter = str(adapter or config.LLAVA_ADAPTER)
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head"],
        )
        self.processor = AutoProcessor.from_pretrained(base, local_files_only=True)
        model = LlavaForConditionalGeneration.from_pretrained(
            base, quantization_config=quant, dtype=torch.bfloat16, device_map={"": device},
            local_files_only=True, use_kernels=False)
        self.model = PeftModel.from_pretrained(model, adapter).eval()
        self.mean_rgb = tuple(int(x * 255) for x in self.processor.image_processor.image_mean)

    @torch.no_grad()
    def read(self, images: list[Image.Image], question: str | None = None,
             batch_size: int = 8, max_new_tokens: int = 24) -> list[str]:
        """Greedy answers, one per image."""
        question = question or config.LLAVA_QUESTION
        tok = self.processor.tokenizer
        old_side = tok.padding_side
        tok.padding_side = "left"
        out: list[str] = []
        try:
            for i in range(0, len(images), batch_size):
                chunk = [pad_to_square(im.convert("RGB"), self.mean_rgb) for im in images[i:i + batch_size]]
                texts = [config.LLAVA_TEMPLATE.format(q=question)] * len(chunk)
                enc = self.processor(images=chunk, text=texts, return_tensors="pt",
                                     padding=True).to(self.model.device)
                enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                          pad_token_id=tok.pad_token_id)
                new = gen[:, enc["input_ids"].shape[1]:]
                out += [t.strip() for t in tok.batch_decode(new, skip_special_tokens=True)]
        finally:
            tok.padding_side = old_side
        return out

    def read_one(self, image: Image.Image, question: str | None = None) -> str:
        return self.read([image], question)[0]

    def unload(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        torch.cuda.empty_cache()
