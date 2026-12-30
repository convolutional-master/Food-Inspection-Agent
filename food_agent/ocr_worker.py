"""PP-OCRv5 worker. Runs under the OCR environment, not vlm-env. Standard library + rapidocr only.

Protocol: one JSON object per line on stdin, one per line on stdout.
  in : {"id": 1, "image": "C:/path/to/image.png"}
  out: {"id": 1, "items": [{"text": "...", "score": 0.98, "quad": [[x, y] x 4]}], "ms": 412.0}
  out: {"id": 1, "error": "..."}                      on failure
The first line written is {"ready": true}.

Usage: python ocr_worker.py <ppocr_weights_dir> [--cuda]
"""
import json
import sys
import time


def build_engine(weights_dir, use_cuda):
    if use_cuda:
        import torch  # noqa: F401  loads the CUDA DLLs that onnxruntime-gpu needs
    import onnxruntime as ort
    from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

    ort.set_default_logger_severity(3)
    return RapidOCR(params={
        "Global.log_level": "error",
        "Global.text_score": 0.3,
        "Global.model_root_dir": weights_dir,
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": OCRVersion.PPOCRV5,
        "Det.model_type": ModelType.SERVER,
        "Det.lang_type": LangDet.CH,
        "Det.thresh": 0.3,
        "Det.box_thresh": 0.5,
        "Det.unclip_ratio": 2.0,
        "Cls.engine_type": EngineType.ONNXRUNTIME,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.SERVER,
        "Rec.lang_type": LangRec.CH,     # the v5 "ch" model covers Chinese, English, digits, symbols
        "EngineConfig.onnxruntime.use_cuda": use_cuda,
    })


def main():
    weights_dir = sys.argv[1]
    use_cuda = "--cuda" in sys.argv[2:]
    import cv2
    import numpy as np

    engine = build_engine(weights_dir, use_cuda)
    out = sys.stdout
    out.write(json.dumps({"ready": True}) + "\n")
    out.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = {}
        try:
            req = json.loads(line)
            # np.fromfile + imdecode handles Windows paths with non-ASCII characters.
            image = cv2.imdecode(np.fromfile(req["image"], dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("could not read image")
            t0 = time.perf_counter()
            res = engine(image, use_det=True, use_cls=False, use_rec=True)
            ms = (time.perf_counter() - t0) * 1000
            items = []
            if res.boxes is not None and res.txts:
                for quad, text, score in zip(res.boxes, res.txts, res.scores):
                    items.append({"text": text, "score": round(float(score), 4),
                                  "quad": [[float(x), float(y)] for x, y in quad]})
            resp = {"id": req.get("id"), "items": items, "ms": round(ms, 1)}
        except Exception as exc:  # report and keep serving
            resp = {"id": req.get("id"), "error": f"{type(exc).__name__}: {exc}"}
        out.write(json.dumps(resp, ensure_ascii=True) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
