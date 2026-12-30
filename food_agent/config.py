"""Paths and model settings. Everything machine-specific lives here.

Every path outside this project is READ ONLY. Nothing here writes into another experiment.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS = PROJECT_ROOT / "datasets"
RESULTS = PROJECT_ROOT / "results"
TRACES = RESULTS / "traces"

# Folder holding the models, datasets and environments; by default the folder above this project.
EXPERIMENTS = Path(os.environ.get("FOOD_AGENT_EXPERIMENTS", PROJECT_ROOT.parent))
VLM_CODE = EXPERIMENTS / "VLM" / "code"

# ---- data -------------------------------------------------------------------------------
EXPIRY_UNIFIED = VLM_CODE / "datasets" / "expiry_unified"
EXPIRY_TEST_JSONL = EXPIRY_UNIFIED / "test.jsonl"     # 665 real photos, each as full and crop

# ---- planner: Qwen3-VL 8B through Ollama --------------------------------------------------
# The instruct tag supports vision and tool calls and has no thinking phase.
# Measured here: about 8.2 GB of GPU memory at num_ctx 8192.
OLLAMA_HOST = "http://127.0.0.1:11434"
QWEN_TAG = "qwen3-vl:8b-instruct"
QWEN_NUM_CTX = 8192

# ---- date reader: LLaVA-1.5-7B + the v2 expiry-date LoRA adapter --------------------------
# Loaded 4-bit (NF4). Recorded scores on the 665 test photos (transformers 4.57.1):
# full photo 0.496 exact / 0.549 digits; crop around the true date box 0.929 / 0.947.
LLAVA_BASE = VLM_CODE / "models" / "llava-1.5-7b-hf"
LLAVA_ADAPTER = LLAVA_BASE / "experiments" / "QLoRA Expiry Dates v2" / "runs" / "v2" / "adapter_best"
LLAVA_QUESTION = "What is the expiry date printed on this product? Answer with the date exactly as printed."
LLAVA_TEMPLATE = "USER: <image>\n{q} ASSISTANT:"

# ---- text finder: PP-OCRv5 server models (ONNX, through RapidOCR), on CPU -----------------
# vlm-env has no OCR runtime, so OCR runs as a worker process under the environment of the
# Digital-Display-Read experiment, which already has rapidocr and onnxruntime.
_DDR = EXPERIMENTS / "Digital-Display-Read" / "Experimentation_Digital_Refrigerator"
OCR_PYTHON = _DDR / ".venv" / "Scripts" / "python.exe"
PPOCR_DIR = _DDR / "weights" / "ppocrv5"

# ---- spoilage: Grounding DINO boxes, then SAM masks ----------------------------------------
GDINO_DIR = VLM_CODE / "models" / "grounding-dino-base"
SAM_DIR = VLM_CODE / "models" / "sam-vit-base"
SAM2_TINY_DIR = VLM_CODE / "experiments" / "grounded_sam2" / "models" / "sam2.1-hiera-tiny"

# ---- challenger: InternVL3.5-4B (bf16, about 9.5 GB of weights; cannot share the GPU with Qwen)
INTERNVL_DIR = VLM_CODE / "models" / "internvl3.5-4b"

# ---- evaluation ---------------------------------------------------------------------------
# "Today" for scoring, fixed so results do not change from one day to the next.
from datetime import date as _date  # noqa: E402

EVAL_REFERENCE = _date(2026, 12, 30)
DATE_SAMPLE_SIZE = 50
DATE_SAMPLE_SEED = 0
DATE_SAMPLE_FILE = RESULTS / "date_sample_50.json"

# ---- spoilage -------------------------------------------------------------------------
# The prompt and thresholds are the defaults of SpoilageSettings in spoilage.py. They and the two
# values below were chosen on the development photos only (scripts/04_spoilage_sweep.py,
# scripts/06_second_opinion.py); the test photos were scored once afterwards.
# On the development photos the outlines alone flagged 36-73% of clean photos, while the planner's
# yes/no look flagged 1% and found 81% of spoiled ones. So the look decides; the outlines show where.
SPOILAGE_SECOND_OPINION = True     # ask the planner a yes/no question about the whole photo
SPOILAGE_FLAG_RULE = "second_look" # "second_look", "either" or "outline": see verdict.decide
SPOILAGE_FLAG_AT = 0.05            # outlined share that counts as "seen" when outlines may decide

# ---- challenger (plan step 7) ---------------------------------------------------------
# InternVL3.5-4B runs under the base Anaconda python, where this checkpoint is known to work.
CHALLENGER_PYTHON = Path(os.environ.get("FOOD_AGENT_CHALLENGER_PYTHON", sys.executable))
