"""Step 1: do Qwen3-VL (Ollama) and LLaVA + adapter fit on the GPU together?

Loads Qwen3-VL, then LLaVA next to it, runs both while both are loaded, and writes
results/fit_check.json. Run with the vlm-env python from the project root:

    python scripts/01_fit_check.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from food_agent import config  # noqa: E402
from food_agent.image_ops import load_image  # noqa: E402
from food_agent.llava_reader import LlavaDateReader  # noqa: E402
from food_agent.ollama_client import OllamaClient, image_to_b64  # noqa: E402
from food_agent.scoring import score  # noqa: E402


def gpu() -> dict:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    used, total = (int(x) for x in out.stdout.strip().splitlines()[0].split(","))
    return {"used_mib": used, "total_mib": total}


def qwen_state(client: OllamaClient) -> dict:
    for m in client.loaded_models():
        if m.get("name") == client.model or m.get("model") == client.model:
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            return {"size_gb": round(size / 1e9, 2), "vram_gb": round(vram / 1e9, 2),
                    "on_gpu_share": round(vram / size, 3) if size else None}
    return {"loaded": False}


def first_rows(n: int) -> list[dict]:
    rows = {}
    with open(config.EXPIRY_TEST_JSONL, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            rows.setdefault(r["source"], {})[r["view"]] = r
            if len(rows) > n:
                break
    return [rows[k] for k in list(rows)[:n]]


def ask_qwen(client: OllamaClient, image) -> tuple[str, float]:
    t0 = time.time()
    reply = client.chat([{"role": "user", "content": config.LLAVA_QUESTION,
                          "images": [image_to_b64(image, max_side=1280)]}], num_predict=32)
    return reply.content, time.time() - t0


def main() -> None:
    report: dict = {"gpu_name": torch.cuda.get_device_name(0), "steps": []}

    def step(name: str, **extra) -> None:
        entry = {"step": name, **gpu(), **extra}
        report["steps"].append(entry)
        print(json.dumps(entry, ensure_ascii=False))

    client = OllamaClient()
    client.unload()
    time.sleep(3)
    step("start (Qwen unloaded)")

    samples = first_rows(8)
    image0 = load_image(samples[0]["full"]["image"])

    answer, secs = ask_qwen(client, image0)
    step("Qwen3-VL loaded", qwen=qwen_state(client), answer=answer, seconds=round(secs, 1))

    t0 = time.time()
    reader = LlavaDateReader()
    step("LLaVA + adapter loaded next to Qwen", seconds=round(time.time() - t0, 1),
         torch_allocated_mib=round(torch.cuda.memory_allocated() / 2**20),
         torch_reserved_mib=round(torch.cuda.memory_reserved() / 2**20))

    # LLaVA reads while Qwen is loaded. One image at a time is how the agent uses it; the
    # batch of 8 is measured last, only to show what batching would cost.
    results = []
    for view in ("full", "crop"):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        preds = reader.read([load_image(s[view]["image"]) for s in samples], batch_size=1)
        secs = time.time() - t0
        for s, p in zip(samples, preds):
            results.append({"source": s[view]["source"], "view": view, "answer": s[view]["answer"],
                            "pred": p, **score(p, s[view]["answer"])})
        step(f"LLaVA read 8 {view} images, one at a time", seconds_per_image=round(secs / len(samples), 2),
             torch_peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
             exact=sum(r["exact"] for r in results if r["view"] == view) / len(samples))

    # Qwen answers again while LLaVA holds its memory: is it still fully on the GPU?
    answer, secs = ask_qwen(client, image0)
    step("Qwen3-VL answers with LLaVA loaded", qwen=qwen_state(client), answer=answer,
         seconds=round(secs, 1))

    peak = max(s["used_mib"] for s in report["steps"])
    total = report["steps"][0]["total_mib"]
    qwen_share = report["steps"][-1]["qwen"].get("on_gpu_share")
    report["peak_used_mib"] = peak
    report["headroom_mib"] = total - peak
    report["fits_together"] = bool(qwen_share and qwen_share >= 0.999 and total - peak >= 1024)
    report["readings"] = results

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    reader.read([load_image(s["full"]["image"]) for s in samples], batch_size=8)
    step("LLaVA read 8 full images in one batch (not used by the agent)",
         seconds_per_image=round((time.time() - t0) / len(samples), 2),
         torch_peak_mib=round(torch.cuda.max_memory_allocated() / 2**20))
    report["batch_of_8_used_mib"] = report["steps"][-1]["used_mib"]

    config.RESULTS.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS / "fit_check.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\none image at a time: peak {peak} MiB of {total} MiB, headroom {total - peak} MiB, "
          f"fits together: {report['fits_together']}")
    print(f"batch of 8: {report['batch_of_8_used_mib']} MiB")
    print(f"wrote {out}")
    reader.unload()


if __name__ == "__main__":
    main()
