from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def _load_model(model_name: str):
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch  # noqa: F401
    from ultralytics import YOLO

    return YOLO(model_name)


def health(model_name: str) -> dict[str, object]:
    try:
        _load_model(model_name)
    except Exception as exc:
        return {"ready": False, "ultralytics_installed": False, "error": str(exc)}
    return {"ready": True, "ultralytics_installed": True}


def detect(model_name: str, image_path: Path, output_path: Path, confidence_threshold: float, source_filename: str) -> dict[str, object]:
    started = time.perf_counter()
    model = _load_model(model_name)
    rgb = np.array(Image.open(image_path).convert("RGB"))
    results = model.predict(rgb, conf=confidence_threshold, verbose=False)
    elapsed = round((time.perf_counter() - started) * 1000, 3)
    annotated = Image.fromarray(results[0].plot()[..., ::-1])
    annotated.save(output_path)
    rows = []
    for rank, box in enumerate(results[0].boxes, start=1):
        cls = int(box.cls[0])
        x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
        area_ratio = ((x2 - x1) * (y2 - y1)) / max(rgb.shape[0] * rgb.shape[1], 1)
        rows.append(
            {
                "source_filename": source_filename,
                "label": model.names.get(cls, str(cls)),
                "confidence": float(box.conf[0]),
                "bbox_x1": x1,
                "bbox_y1": y1,
                "bbox_x2": x2,
                "bbox_y2": y2,
                "proposal_area_ratio": round(float(area_ratio), 4),
                "inference_time_ms": elapsed,
                "detector": "ultralytics_yolo",
                "proposal_rank": rank,
            }
        )
    return {"ok": True, "elapsed_ms": elapsed, "rows": rows, "annotated_path": str(output_path)}


def main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[1] == "--health":
        print(json.dumps(health(argv[2])))
        return 0
    if len(argv) >= 7 and argv[1] == "--detect":
        payload = detect(
            argv[2],
            Path(argv[3]),
            Path(argv[4]),
            float(argv[5]),
            argv[6],
        )
        print(json.dumps(payload))
        return 0
    print(json.dumps({"ok": False, "error": "invalid arguments"}))
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
