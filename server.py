"""Food Inspection Agent: the web app.

Start it with the vlm-env python from the project root:

    python server.py                 # then open http://127.0.0.1:8600

The models load once in a background thread. Inspections run one at a time (one GPU), and each
one is saved under results/inspections/.

Settings (environment variables):
    FOOD_AGENT_PORT             port to listen on                     (default 8600)
    FOOD_AGENT_HOST             address to listen on                  (default 127.0.0.1)
    FOOD_AGENT_SPOILAGE_DEVICE  cpu or cuda for Grounding DINO + SAM  (default cpu)
    FOOD_AGENT_VIEW_ONLY        1 = load no models; browse saved inspections and results only
"""
from __future__ import annotations

import io
import json
import os
import queue
import re
import threading
import time
import traceback
import uuid
from datetime import date
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from food_agent import config, store
from food_agent.samples import demo_cases, expected_on, test_cases
from food_agent.verdict import LIMITS

WEB = config.PROJECT_ROOT / "web"
PORT = int(os.environ.get("FOOD_AGENT_PORT", "8600"))
HOST = os.environ.get("FOOD_AGENT_HOST", "127.0.0.1")
SPOILAGE_DEVICE = os.environ.get("FOOD_AGENT_SPOILAGE_DEVICE", "cpu")
VIEW_ONLY = os.environ.get("FOOD_AGENT_VIEW_ONLY", "") not in ("", "0")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_SIDE = 2400

app = FastAPI(title="Food Inspection Agent", docs_url=None, redoc_url=None)

STATE = {"status": "loading", "error": None, "inspector": None, "loaded_seconds": None}
JOBS: dict[str, dict] = {}
QUEUE: "queue.Queue[str]" = queue.Queue()


# ------------------------------------------------------------------------------ the worker
def _worker() -> None:
    """Loads the models, then runs queued inspections one at a time."""
    t0 = time.time()
    try:
        from food_agent.inspector import Inspector
        from food_agent.ollama_client import OllamaClient
        try:        # The planner runs in Ollama: check it answers, which also loads it onto the GPU.
            OllamaClient().chat([{"role": "user", "content": "Reply with the word ready."}], num_predict=8)
        except Exception as exc:
            raise RuntimeError(f"The planner {config.QWEN_TAG} did not answer at {config.OLLAMA_HOST}. "
                               f"Start Ollama, then restart this app. ({type(exc).__name__}: {exc})") from exc
        STATE["inspector"] = Inspector(spoilage_device=SPOILAGE_DEVICE)
        # Start the OCR worker now (about 20 s), so the first inspection does not pay for it.
        STATE["inspector"].ocr.find_text(Image.new("RGB", (320, 200), "white"))
        STATE["status"], STATE["loaded_seconds"] = "ready", round(time.time() - t0, 1)
        print(f"Models ready after {STATE['loaded_seconds']} s.", flush=True)
    except Exception as exc:
        STATE["status"], STATE["error"] = "error", f"{type(exc).__name__}: {exc}"[:600]
        traceback.print_exc()
        return
    while True:
        job_id = QUEUE.get()
        job = JOBS[job_id]
        job.update(status="running", stage="Starting", started=time.time())
        try:
            report = STATE["inspector"].inspect(
                job["label"], job["food"], job["today"], check_spoilage=job["check_spoilage"],
                progress=lambda stage: job.update(stage=stage))
            record = store.save_inspection(report, job["label"], job["food"], job["today"], job["meta"])
            job.update(status="done", stage="Done", inspection_id=record["id"])
        except Exception as exc:
            traceback.print_exc()
            job.update(status="error", error=f"{type(exc).__name__}: {exc}")
        finally:
            job["label"] = job["food"] = None          # free the images
            job["finished"] = time.time()
            done = sorted((j for j in JOBS.items() if "finished" in j[1]), key=lambda j: j[1]["finished"])
            for old_id, _ in done[:-200]:              # keep the last 200 finished jobs
                JOBS.pop(old_id, None)


def _open(data: bytes) -> Image.Image:
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception as exc:
        raise HTTPException(400, f"That file could not be read as an image ({type(exc).__name__}).")
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE))
    return image


async def _read_upload(upload: UploadFile | None) -> Image.Image | None:
    if upload is None or not upload.filename:
        return None
    data = await upload.read()
    if not data:
        return None
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The photo is larger than 25 MB.")
    return _open(data)


def _with_urls(record: dict) -> dict:
    out = dict(record)
    out["urls"] = {k: f"/files/{record['id']}/{v}" for k, v in record.get("files", {}).items()}
    return out


# ------------------------------------------------------------------------------ pages and API
@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/status")
def status():
    waiting = sum(1 for j in JOBS.values() if j["status"] in ("queued", "running"))
    return {"status": STATE["status"], "error": STATE["error"], "loaded_seconds": STATE["loaded_seconds"],
            "queue": waiting, "spoilage_device": SPOILAGE_DEVICE, "limits": LIMITS,
            "today": date.today().isoformat(),
            "models": {"planner": config.QWEN_TAG, "reader": "LLaVA-1.5-7B + expiry-date adapter v2",
                       "text": "PP-OCRv5", "spoilage": "Grounding DINO + SAM"}}


@app.post("/api/inspect")
async def inspect(label: UploadFile | None = File(None), food: UploadFile | None = File(None),
                  sample: str = Form(""), compare_with: str = Form(""), check_spoilage: str = Form("true")):
    """Queue an inspection. Give photos, or the id of a sample case.

    The printed date is compared with today's date. ``compare_with`` is for test scripts only:
    it backdates the comparison, and the saved record is marked as a test run.
    """
    if STATE["status"] == "error":
        raise HTTPException(503, f"The models did not load: {STATE['error']}")
    if STATE["status"] == "view-only":
        raise HTTPException(503, "The app was started in view-only mode, so it cannot inspect. "
                                 "Restart it without FOOD_AGENT_VIEW_ONLY.")
    real_today = date.today()
    try:
        today = date.fromisoformat(compare_with) if compare_with else real_today
    except ValueError:
        raise HTTPException(400, "compare_with must be a date like 2026-12-30.")
    backdated = today != real_today
    meta: dict = {}
    if sample:
        case = next((c for c in test_cases() if c["id"] == sample), None)
        if case is None:
            raise HTTPException(404, "No such sample.")
        label_img = _open(Path(case["label_path"]).read_bytes())
        food_img = _open(Path(case["food_path"]).read_bytes()) if case["food_path"] else None
        meta = {"sample": case["id"], "title": case["title"] if backdated else case["page_title"],
                "label_answer": case["label_answer"],
                "food_kind": case["food_kind"], "food_truth_spoiled": case["food_truth_spoiled"],
                "expected_verdict": expected_on(case, today)}
    else:
        label_img, food_img = await _read_upload(label), await _read_upload(food)
        meta = {"label_name": label.filename if label and label.filename else None,
                "food_name": food.filename if food and food.filename else None}
    if label_img is None and food_img is None:
        raise HTTPException(400, "Upload at least one photo.")
    meta["run_on"] = real_today.isoformat()
    meta["test_date"] = backdated

    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"status": "queued", "stage": "Waiting for the models" if STATE["status"] != "ready"
                    else "Queued", "label": label_img, "food": food_img, "today": today,
                    "check_spoilage": check_spoilage.lower() not in ("false", "0", "no", "off"),
                    "meta": meta, "created": time.time()}
    QUEUE.put(job_id)
    return {"job": job_id}


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    j = JOBS.get(job_id)
    if j is None:
        raise HTTPException(404, "No such job.")
    out = {"status": j["status"], "stage": j.get("stage"), "error": j.get("error"),
           "inspection_id": j.get("inspection_id"),
           "elapsed": round(time.time() - j.get("started", j["created"]), 1)}
    if j["status"] == "queued" and STATE["status"] == "loading":
        out["stage"] = "Loading the models (about a minute the first time)"
    return out


@app.get("/api/inspections")
def inspections():
    return [_with_urls(r) for r in store.list_inspections()]


@app.get("/api/inspections/{inspection_id}")
def inspection(inspection_id: str):
    record = store.load_inspection(inspection_id)
    if record is None:
        raise HTTPException(404, "No such inspection.")
    return _with_urls(record)


@app.delete("/api/inspections/{inspection_id}")
def delete_inspection(inspection_id: str):
    if not store.delete_inspection(inspection_id):
        raise HTTPException(404, "No such inspection.")
    return {"deleted": inspection_id}


@app.get("/api/samples")
def samples():
    today = date.today()
    return [{"id": c["id"], "title": c["page_title"], "label_answer": c["label_answer"], "food_kind": c["food_kind"],
             "compare_with": today.isoformat(), "expected_verdict": expected_on(c, today),
             "label_url": f"/api/samples/{c['id']}/label", "food_url": f"/api/samples/{c['id']}/food"
             if c["food_path"] else None} for c in demo_cases()]


@app.get("/api/samples/{case_id}/{which}")
def sample_image(case_id: str, which: str):
    case = next((c for c in test_cases() if c["id"] == case_id), None)
    path = case and case.get(f"{which}_path") if which in ("label", "food") else None
    if not path:
        raise HTTPException(404, "No such sample photo.")
    return FileResponse(path, media_type="image/jpeg")


def _json(name: str):
    path = config.RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@app.get("/api/results")
def results():
    """The measured results, trimmed to what the page shows."""
    out: dict = {"date": None, "spoilage": None, "fit": None, "end_to_end": None}
    base, agent = _json("date_baselines.json"), _json("date_agent.json")
    if base or agent:
        names = {"llava_full": "LLaVA alone, whole photo",
                 "fixed_pipeline": "Fixed pipeline: find text, crop, LLaVA reads",
                 "ocr_only": "PP-OCRv5 text alone",
                 "qwen_full": "Qwen3-VL alone, whole photo",
                 "llava_true_crop": "LLaVA on the true date crop (ceiling)"}
        rows = []
        for key, name in names.items():
            s = (base or {}).get("summary", {}).get(key)
            if s:
                rows.append({"key": key, "name": name, **{k: s[k] for k in ("exact", "same_date", "digits",
                                                                              "sec_per_photo")}})
        if agent:
            s = agent["summary"]
            rows.append({"key": "agent", "name": "Date agent: Qwen3-VL plans, tools look, LLaVA reads",
                         **{k: s[k] for k in ("exact", "same_date", "digits", "sec_per_photo")}})
        out["date"] = {"n": (agent or base)["n"], "rows": rows,
                       "agent": {k: agent["summary"].get(k) for k in (
                           "mean_steps", "confident_share", "exact_when_confident", "same_date_when_confident",
                           "tool_calls", "ended")} if agent else None}
    spoil = _json("spoilage_test.json")
    if spoil:
        out["spoilage"] = {"groups": spoil["groups"], "overall": spoil["overall"], "settings": spoil["settings"],
                           "flag_at": spoil.get("flag_at"), "combined": _json("spoilage_combined_test.json")}
    fresh = _json("date_agent_fresh.json")
    if fresh and out["date"]:
        out["date"]["fresh"] = {"n": fresh["n"], **{k: fresh["summary"].get(k) for k in (
            "exact", "same_date", "digits", "sec_per_photo", "confident_share", "same_date_when_confident",
            "exact_when_confident")}, "baselines": fresh.get("baselines")}
    fit = _json("fit_check.json")
    if fit:
        out["fit"] = {"gpu": fit["gpu_name"], "peak_gb": round(fit["peak_used_mib"] / 1024, 1),
                      "total_gb": round(fit["steps"][0]["total_mib"] / 1024, 1),
                      "headroom_gb": round(fit["headroom_mib"] / 1024, 1)}
    e2e = _json("end_to_end.json")
    if e2e:
        out["end_to_end"] = {"summary": e2e["summary"], "cases": e2e["cases"]}
    out["challenger"] = _json("challenger_report.json")
    out["today_check"] = _json("today_check.json")
    return out


_TEST_PHOTO = re.compile(r"^test_\d{5}\.jpg$")


@app.get("/api/failures")
def failures():
    out = {"date": [], "spoilage": []}
    for name, group in (("date_agent.json", "the 50 photos used while building"),
                        ("date_agent_fresh.json", "the 100 further photos")):
        agent = _json(name)
        if not agent:
            continue
        for r in agent["rows"]:
            if not r["score"]["exact"]:
                out["date"].append({"source": r["source"], "answer": r["answer"], "pred": r["pred"],
                                    "same_date": bool(r["score"]["same_date"]), "tools": r["tools"],
                                    "readings": r["readings"], "ocr_dates": r["ocr_dates"],
                                    "first_look": r.get("first_look"), "confident": r["confident"],
                                    "group": group, "url": f"/api/test-photo/{r['source']}"})
        out["date_n"] = out.get("date_n", 0) + agent["n"]
    folder = config.RESULTS / "spoilage_overlays" / "test"
    if folder.exists():
        out["spoilage"] = [{"name": f.stem.replace("__", ": ").replace("_", " "),
                            "url": f"/overlays/test/{f.name}"} for f in sorted(folder.glob("*.jpg"))]
    return out


@app.get("/api/test-photo/{name}")
def test_photo(name: str):
    if not _TEST_PHOTO.match(name):
        raise HTTPException(404, "No such photo.")
    path = config.EXPIRY_UNIFIED / "images" / "expdate_products_real" / "full" / name
    if not path.exists():
        raise HTTPException(404, "No such photo.")
    return FileResponse(path, media_type="image/jpeg")


@app.exception_handler(HTTPException)
async def http_error(_, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


store.INSPECTIONS.mkdir(parents=True, exist_ok=True)
(config.RESULTS / "spoilage_overlays").mkdir(parents=True, exist_ok=True)
app.mount("/files", StaticFiles(directory=store.INSPECTIONS), name="files")
app.mount("/overlays", StaticFiles(directory=config.RESULTS / "spoilage_overlays"), name="overlays")
app.mount("/static", StaticFiles(directory=WEB), name="static")


if __name__ == "__main__":
    if VIEW_ONLY:
        STATE["status"] = "view-only"
    else:
        threading.Thread(target=_worker, daemon=True).start()
    print(f"Food Inspection Agent: http://{HOST}:{PORT}   "
          f"({'view only, no models' if VIEW_ONLY else 'models are loading in the background'})", flush=True)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
