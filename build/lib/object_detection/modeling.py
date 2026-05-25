from __future__ import annotations

import importlib
import json
import os
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from . import config
from .features import build_features
from .util import append_jsonl, read_csv, utc_now_iso, write_csv, write_json


def _optional_import(name: str):
    try:
        if name == "ultralytics":
            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
            import torch  # noqa: F401
        return importlib.import_module(name)
    except Exception:
        return None


def _yolo_opt_in_enabled() -> bool:
    return os.getenv("OBJECT_DETECTION_USE_YOLO", "").strip().lower() in {"1", "true", "yes"}


def _yolo_worker_path() -> Path:
    return Path(__file__).with_name("yolo_worker.py")


def _run_yolo_worker(*args: str) -> dict | None:
    command = [
        os.getenv("PYTHON", "python"),
        str(_yolo_worker_path()),
        *args,
    ]
    environment = os.environ.copy()
    environment.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            env=environment,
            timeout=300,
        )
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    try:
        return json.loads(completed.stdout.strip())
    except json.JSONDecodeError:
        return None


def detector_capabilities() -> dict[str, object]:
    yolo_payload = _run_yolo_worker("--health", config.YOLO_MODEL_NAME) if _yolo_opt_in_enabled() else None
    yolo_loaded = bool(yolo_payload and yolo_payload.get("ready"))
    return {
        "fallback_detector": True,
        "yolo_opt_in_enabled": _yolo_opt_in_enabled(),
        "ultralytics_installed": bool(yolo_payload and yolo_payload.get("ultralytics_installed")),
        "yolo_ready": yolo_loaded,
    }


def _load_benchmark_manifest() -> dict:
    if not config.BENCHMARK_MANIFEST_PATH.exists():
        return {}
    return json.loads(config.BENCHMARK_MANIFEST_PATH.read_text(encoding="utf-8"))


def _benchmark_cases(frame: pd.DataFrame) -> list[dict]:
    payload = _load_benchmark_manifest()
    if payload.get("cases"):
        return payload["cases"]
    cases = []
    images = payload.get("images", {})
    for row in frame.itertuples():
        benchmark = images.get(row.source_filename, {})
        cases.append(
            {
                "case_id": row.source_filename,
                "source_filename": row.source_filename,
                "focus_count": int(benchmark.get("focus_count", getattr(row, config.TARGET_COLUMN))),
                "focus_summary": str(benchmark.get("focus_summary", "")),
                "scene_type": str(benchmark.get("scene_type", "unknown")),
                "focus_objects": benchmark.get("focus_objects", []),
            }
        )
    return cases


def _component_boxes(mask: np.ndarray, min_area: int) -> list[tuple[int, int, int, int, int]]:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    boxes: list[tuple[int, int, int, int, int]] = []
    for y in range(height):
        for x in range(width):
            if not mask[y, x] or visited[y, x]:
                continue
            stack = [(y, x)]
            visited[y, x] = True
            min_x = max_x = x
            min_y = max_y = y
            area = 0
            while stack:
                cy, cx = stack.pop()
                area += 1
                min_x = min(min_x, cx)
                max_x = max(max_x, cx)
                min_y = min(min_y, cy)
                max_y = max(max_y, cy)
                for ny in range(max(0, cy - 1), min(height, cy + 2)):
                    for nx in range(max(0, cx - 1), min(width, cx + 2)):
                        if mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
            if area >= min_area:
                boxes.append((min_x, min_y, max_x, max_y, area))
    return boxes


def _iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    intersection = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(ax2 - ax1, 0) * max(ay2 - ay1, 0)
    area_b = max(bx2 - bx1, 0) * max(by2 - by1, 0)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def _box_aspect_ratio(box: tuple[int, int, int, int]) -> float:
    width = max(box[2] - box[0], 1)
    height = max(box[3] - box[1], 1)
    return float(width / height)


def _peak_proposals(saliency: np.ndarray, preview_size: tuple[int, int], threshold: float) -> list[tuple[int, int, int, int, float]]:
    proposals: list[tuple[int, int, int, int, float]] = []
    height, width = saliency.shape
    working = saliency.copy()
    suppression_radius = max(6, min(height, width) // 10)
    sizes = [(0.18, 0.26), (0.28, 0.36)]
    for _ in range(config.MAX_FALLBACK_PROPOSALS * 2):
        peak_index = int(np.argmax(working))
        peak_score = float(working.flat[peak_index])
        if peak_score < threshold:
            break
        peak_y, peak_x = np.unravel_index(peak_index, working.shape)
        for width_ratio, height_ratio in sizes:
            half_width = max(6, int(width * width_ratio / 2))
            half_height = max(6, int(height * height_ratio / 2))
            x1 = max(0, peak_x - half_width)
            y1 = max(0, peak_y - half_height)
            x2 = min(width - 1, peak_x + half_width)
            y2 = min(height - 1, peak_y + half_height)
            proposals.append((x1, y1, x2, y2, peak_score))
        y1 = max(0, peak_y - suppression_radius)
        y2 = min(height, peak_y + suppression_radius)
        x1 = max(0, peak_x - suppression_radius)
        x2 = min(width, peak_x + suppression_radius)
        working[y1:y2, x1:x2] = 0.0
    return proposals


def _non_max_suppression(rows: list[dict], threshold: float = 0.2) -> list[dict]:
    kept: list[dict] = []
    for row in sorted(rows, key=lambda item: item["confidence"], reverse=True):
        candidate = (row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"])
        if all(_iou(candidate, (existing["bbox_x1"], existing["bbox_y1"], existing["bbox_x2"], existing["bbox_y2"])) < threshold for existing in kept):
            kept.append(row)
    return kept[: config.MAX_FALLBACK_PROPOSALS]


def _attention_heatmap(preview: Image.Image, saliency: np.ndarray) -> Image.Image:
    normalized = saliency - saliency.min()
    denominator = float(normalized.max()) or 1.0
    normalized = normalized / denominator
    heat = Image.fromarray((normalized * 255).astype("uint8"), mode="L").resize(preview.size)
    colored = ImageOps.colorize(heat, black="#08142b", mid="#38bdf8", white="#fb923c").convert("RGBA")
    colored.putalpha(148)
    return Image.alpha_composite(preview.convert("RGBA"), colored).convert("RGB")


def _crop_gallery(preview: Image.Image, rows: list[dict]) -> list[Image.Image]:
    gallery: list[Image.Image] = []
    for row in rows[: config.MAX_FALLBACK_PROPOSALS]:
        x_pad = max(int((row["bbox_x2"] - row["bbox_x1"]) * 0.08), 8)
        y_pad = max(int((row["bbox_y2"] - row["bbox_y1"]) * 0.08), 8)
        crop = preview.crop(
            (
                max(0, row["bbox_x1"] - x_pad),
                max(0, row["bbox_y1"] - y_pad),
                min(preview.width, row["bbox_x2"] + x_pad),
                min(preview.height, row["bbox_y2"] + y_pad),
            )
        )
        framed = ImageOps.expand(crop, border=8, fill="#0f172a")
        caption = ImageDraw.Draw(framed)
        caption.text((12, 10), f"#{row.get('proposal_rank', 0)} {row['confidence']:.2f}", fill="#f8fafc")
        gallery.append(framed)
    return gallery


def fallback_detect_pil(
    image: Image.Image,
    confidence_threshold: float = 0.35,
    source_filename: str = "uploaded",
) -> tuple[Image.Image, list[dict], float, dict[str, object]]:
    started = time.perf_counter()
    preview = image.convert("RGB")
    scale = min(1.0, 320 / max(preview.width, preview.height))
    work_size = (max(64, int(preview.width * scale)), max(64, int(preview.height * scale)))
    work = preview.resize(work_size)
    gray = np.asarray(work.convert("L"), dtype=np.float32) / 255.0
    blurred = np.asarray(work.filter(ImageFilter.GaussianBlur(radius=4)).convert("L"), dtype=np.float32) / 255.0
    edge_x = np.pad(np.abs(np.diff(gray, axis=1)), ((0, 0), (0, 1)), mode="edge")
    edge_y = np.pad(np.abs(np.diff(gray, axis=0)), ((0, 1), (0, 0)), mode="edge")
    edge_response = (edge_x + edge_y) / 2
    local_contrast = np.abs(gray - blurred)
    saliency = (edge_response * 0.62) + (local_contrast * 0.38)
    thresholds = [
        max(float(np.quantile(saliency, 0.76)), float(saliency.mean() + saliency.std() * 0.35)),
        max(float(np.quantile(saliency, 0.86)), float(saliency.mean() + saliency.std() * 0.7)),
        max(float(np.quantile(saliency, 0.93)), float(saliency.mean() + saliency.std() * 1.05)),
    ]

    scale_x = preview.width / work.width
    scale_y = preview.height / work.height
    rows: list[dict] = []
    for threshold_index, threshold in enumerate(thresholds, start=1):
        mask = saliency >= threshold
        area_ratio = [0.006, 0.003, 0.0014][threshold_index - 1]
        min_area = max(16, int(mask.shape[0] * mask.shape[1] * area_ratio))
        components = _component_boxes(mask, min_area=min_area)
        for min_x, min_y, max_x, max_y, area in components:
            aspect_ratio = _box_aspect_ratio((min_x, min_y, max_x, max_y))
            if aspect_ratio < 0.18 or aspect_ratio > 5.5:
                continue
            component_saliency = float(saliency[min_y : max_y + 1, min_x : max_x + 1].mean())
            box_x1 = max(0, int((min_x - 2) * scale_x))
            box_y1 = max(0, int((min_y - 2) * scale_y))
            box_x2 = min(preview.width - 1, int((max_x + 3) * scale_x))
            box_y2 = min(preview.height - 1, int((max_y + 3) * scale_y))
            normalized_area = area / max(mask.shape[0] * mask.shape[1], 1)
            confidence = float(np.clip(0.12 + (component_saliency * 0.95) + min(normalized_area * 5.0, 0.28), 0.05, 0.99))
            if confidence < confidence_threshold:
                continue
            rows.append(
                {
                    "source_filename": source_filename,
                    "label": "saliency region",
                    "confidence": confidence,
                    "bbox_x1": box_x1,
                    "bbox_y1": box_y1,
                    "bbox_x2": box_x2,
                    "bbox_y2": box_y2,
                    "proposal_area_ratio": round(float(normalized_area), 4),
                    "inference_time_ms": 0.0,
                    "detector": "fallback_saliency_detector",
                }
            )

    peak_threshold = max(float(saliency.mean() + saliency.std() * 0.4), float(np.quantile(saliency, 0.8)))
    for min_x, min_y, max_x, max_y, peak_score in _peak_proposals(saliency, preview.size, peak_threshold):
        aspect_ratio = _box_aspect_ratio((min_x, min_y, max_x, max_y))
        if aspect_ratio < 0.2 or aspect_ratio > 4.5:
            continue
        box_x1 = max(0, int(min_x * scale_x))
        box_y1 = max(0, int(min_y * scale_y))
        box_x2 = min(preview.width - 1, int(max_x * scale_x))
        box_y2 = min(preview.height - 1, int(max_y * scale_y))
        area_ratio = ((max_x - min_x) * (max_y - min_y)) / max(work.width * work.height, 1)
        confidence = float(np.clip(0.1 + (peak_score * 0.9) + min(area_ratio * 3.0, 0.18), 0.05, 0.92))
        if confidence >= confidence_threshold:
            rows.append(
                {
                    "source_filename": source_filename,
                    "label": "saliency peak window",
                    "confidence": confidence,
                    "bbox_x1": box_x1,
                    "bbox_y1": box_y1,
                    "bbox_x2": box_x2,
                    "bbox_y2": box_y2,
                    "proposal_area_ratio": round(float(area_ratio), 4),
                    "inference_time_ms": 0.0,
                    "detector": "fallback_saliency_detector",
                }
            )

    rows = _non_max_suppression(rows, threshold=0.18)
    if not rows:
        rows = [
            {
                "source_filename": source_filename,
                "label": "fallback whole frame",
                "confidence": float(np.clip(saliency.mean() * 1.8, 0.05, 0.55)),
                "bbox_x1": 0,
                "bbox_y1": 0,
                "bbox_x2": preview.width - 1,
                "bbox_y2": preview.height - 1,
                "proposal_area_ratio": 1.0,
                "inference_time_ms": 0.0,
                "detector": "fallback_saliency_detector",
            }
        ]

    elapsed = round((time.perf_counter() - started) * 1000, 3)
    draw = ImageDraw.Draw(preview)
    for index, row in enumerate(rows, start=1):
        row["inference_time_ms"] = elapsed
        row["proposal_rank"] = index
        draw.rectangle([row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"]], outline="#f97316", width=3)
        draw.text((row["bbox_x1"] + 4, max(2, row["bbox_y1"] - 18)), f"{index}:{row['confidence']:.2f}", fill="#f97316")
    extras = {
        "attention_heatmap": _attention_heatmap(preview, saliency),
        "crop_gallery": _crop_gallery(preview, rows),
        "attention_story": (
            "The local-first detector highlights salient regions, ranks up to four proposals, and reports coverage/count evidence "
            "instead of claiming semantic recognition."
        ),
        "semantic_labels_available": False,
        "saliency_thresholds": [round(float(value), 4) for value in thresholds],
        "mean_saliency": round(float(saliency.mean()), 4),
        "max_saliency": round(float(saliency.max()), 4),
    }
    return preview, rows, elapsed, extras


def _detect_with_yolo(image: Image.Image, source_filename: str, confidence_threshold: float) -> tuple[Image.Image, list[dict], float] | None:
    config.TMP_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = int(time.time() * 1000)
    input_path = config.TMP_DIR / f"yolo-input-{timestamp}.png"
    output_path = config.TMP_DIR / f"yolo-output-{timestamp}.png"
    image.convert("RGB").save(input_path)
    payload = _run_yolo_worker("--detect", config.YOLO_MODEL_NAME, str(input_path), str(output_path), str(confidence_threshold), source_filename)
    input_path.unlink(missing_ok=True)
    if not payload or not payload.get("ok"):
        output_path.unlink(missing_ok=True)
        return None
    annotated = Image.open(output_path).convert("RGB")
    annotated.load()
    output_path.unlink(missing_ok=True)
    rows = payload.get("rows", [])
    elapsed = float(payload.get("elapsed_ms", 0.0))
    return annotated, rows, elapsed


def detect_image(
    image: Image.Image,
    confidence_threshold: float = 0.35,
    source_filename: str = "uploaded",
    model=None,
) -> tuple[Image.Image, list[dict], dict[str, object]]:
    detector = model if model is not None else ("yolo_subprocess" if _yolo_opt_in_enabled() else None)
    if detector == "fallback":
        detector = None
    if detector is not None:
        yolo_result = _detect_with_yolo(image, source_filename, confidence_threshold)
        if yolo_result is not None:
            annotated, rows, elapsed = yolo_result
            return annotated, rows, {
                "detector_mode": "ultralytics_yolo",
                "inference_time_ms": elapsed,
                "semantic_labels_available": True,
                "attention_heatmap": None,
                "crop_gallery": _crop_gallery(image.convert("RGB"), rows),
                "attention_story": "YOLO semantic mode is active, so labels and boxes come from the opt-in detector instead of the default saliency analysis path.",
            }
    annotated, rows, elapsed, extras = fallback_detect_pil(image, confidence_threshold=confidence_threshold, source_filename=source_filename)
    return annotated, rows, {"detector_mode": "fallback_saliency_detector", "inference_time_ms": elapsed, **extras}


def _synthetic_detections(row: pd.Series) -> list[dict]:
    count = int(max(1, row.get("object_count", 1)))
    width = float(row.get("image_width", 640))
    height = float(row.get("image_height", 480))
    rows = []
    for index in range(count):
        fraction = (index + 1) / (count + 1)
        box_w = width * 0.18
        box_h = height * 0.18
        x1 = max(0, width * fraction - box_w / 2)
        y1 = max(0, height * (0.35 + 0.2 * (index % 3)) - box_h / 2)
        rows.append(
            {
                "source_filename": row.get("source_filename", "sample.jpg"),
                "label": "synthetic candidate",
                "confidence": float(np.clip(0.5 + row.get("edge_density", 0.2), 0.35, 0.95)),
                "bbox_x1": round(x1, 2),
                "bbox_y1": round(y1, 2),
                "bbox_x2": round(min(width, x1 + box_w), 2),
                "bbox_y2": round(min(height, y1 + box_h), 2),
                "proposal_area_ratio": round(float((box_w * box_h) / max(width * height, 1)), 4),
                "inference_time_ms": 1.0,
                "detector": "fallback_synthetic_detector",
                "proposal_rank": index + 1,
            }
        )
    return rows


def _best_box_coverages(predicted: pd.DataFrame, focus_objects: list[dict]) -> tuple[list[float], int]:
    coverages: list[float] = []
    matched_indices: set[int] = set()
    for focus_object in focus_objects:
        expected_box = tuple(float(value) for value in focus_object["bbox"])
        best_iou = 0.0
        best_index = None
        for index, row in enumerate(predicted.itertuples()):
            predicted_box = (float(row.bbox_x1), float(row.bbox_y1), float(row.bbox_x2), float(row.bbox_y2))
            score = _iou(predicted_box, expected_box)
            if score > best_iou:
                best_iou = score
                best_index = index
        coverages.append(best_iou)
        if best_index is not None and best_iou >= 0.1:
            matched_indices.add(best_index)
    return coverages, len(matched_indices)


def _expected_semantic_label(label: str) -> str:
    normalized = str(label).lower()
    if any(token in normalized for token in ["pedestrian", "coach", "person", "subject"]):
        return "person"
    if "bus" in normalized:
        return "bus"
    return normalized.split("_")[0]


def _semantic_label_matches(predicted: pd.DataFrame, focus_objects: list[dict]) -> tuple[float, int]:
    if predicted.empty or not focus_objects:
        return 0.0, 0
    matches = 0
    for focus_object in focus_objects:
        expected_label = _expected_semantic_label(str(focus_object.get("label", "focus")))
        expected_box = tuple(float(value) for value in focus_object["bbox"])
        best_iou = 0.0
        best_label = ""
        for row in predicted.itertuples():
            predicted_box = (float(row.bbox_x1), float(row.bbox_y1), float(row.bbox_x2), float(row.bbox_y2))
            score = _iou(predicted_box, expected_box)
            if score > best_iou:
                best_iou = score
                best_label = str(getattr(row, "label", "")).lower()
        if best_iou >= 0.1 and best_label == expected_label:
            matches += 1
    return float(matches / len(focus_objects)), matches


def _benchmark_rows(cases: list[dict], detections: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    grouped = detections.groupby("source_filename") if not detections.empty else None
    for case in cases:
        source_filename = str(case["source_filename"])
        predicted = grouped.get_group(source_filename) if grouped is not None and source_filename in grouped.groups else pd.DataFrame()
        focus_objects = case.get("focus_objects", [])
        coverages, matched_count = _best_box_coverages(predicted, focus_objects)
        label_match_rate, label_matches = _semantic_label_matches(predicted, focus_objects)
        total_proposals = int(len(predicted))
        focus_count = int(case.get("focus_count", 0))
        latency = float(predicted["inference_time_ms"].mean()) if not predicted.empty else 0.0
        rows.append(
            {
                "case_id": str(case.get("case_id", source_filename)),
                "source_filename": source_filename,
                "scene_type": str(case.get("scene_type", "unknown")),
                "actual_count": focus_count,
                "prediction": matched_count,
                "total_proposals": total_proposals,
                "count_error": abs(matched_count - focus_count),
                "count_shortfall": max(focus_count - matched_count, 0),
                "proposal_surplus": max(total_proposals - focus_count, 0),
                "best_box_coverage_iou": round(float(np.mean(coverages)) if coverages else 0.0, 4),
                "coverage_iou": round(float(np.mean(coverages)) if coverages else 0.0, 4),
                "coverage_pass": bool(coverages and float(np.mean(coverages)) >= 0.35),
                "semantic_focus_matches": int(label_matches),
                "semantic_label_match_rate": round(float(label_match_rate), 4),
                "focus_labels": ", ".join(str(item.get("label", "focus")) for item in focus_objects),
                "focus_summary": str(case.get("focus_summary", "")),
                "latency_ms": latency,
                "detector_mode": str(predicted["detector"].iloc[0]) if not predicted.empty else "no_detections",
            }
        )
    return pd.DataFrame(rows)


def _evaluate_detector(
    frame: pd.DataFrame,
    detector,
    annotated_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    detection_rows: list[dict] = []
    timings = []
    if annotated_dir is not None:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    for _, row in frame.iterrows():
        image_path = Path(str(row.get("image_path", "")))
        if str(row.get("image_path", "")).strip() and image_path.is_file():
            with Image.open(image_path) as image:
                annotated, rows, meta = detect_image(image, confidence_threshold=0.35, source_filename=image_path.name, model=detector)
            if annotated_dir is not None:
                annotated.save(annotated_dir / image_path.name)
            elapsed = float(meta["inference_time_ms"])
        else:
            rows = _synthetic_detections(row)
            elapsed = float(np.mean([item["inference_time_ms"] for item in rows])) if rows else 0.0
        detection_rows.extend(rows)
        timings.append(elapsed)

    detections = pd.DataFrame(detection_rows)
    cases = _benchmark_cases(frame)
    benchmark_details = _benchmark_rows(cases, detections)
    average_ms = float(np.mean(timings)) if timings else 0.0
    fps = float(1000 / average_ms) if average_ms else 0.0
    uses_yolo = bool(detector == "yolo_subprocess" or (not detections.empty and detections["detector"].astype(str).eq("ultralytics_yolo").any()))
    benchmark = {
        "detector": "ultralytics_yolo" if uses_yolo else "fallback_saliency_detector",
        "images": int(len(frame)),
        "cases": int(len(benchmark_details)),
        "detections": int(len(detections)),
        "average_inference_time_ms": average_ms,
        "estimated_fps": fps,
        "mean_proposals_per_image": float(benchmark_details["total_proposals"].mean()) if not benchmark_details.empty else 0.0,
        "mean_count_error": float(benchmark_details["count_error"].mean()) if not benchmark_details.empty else 0.0,
        "perfect_count_rate": float((benchmark_details["count_error"] == 0).mean()) if not benchmark_details.empty else 0.0,
        "mean_best_box_coverage_iou": float(benchmark_details["best_box_coverage_iou"].mean()) if not benchmark_details.empty else 0.0,
        "mean_coverage_iou": float(benchmark_details["coverage_iou"].mean()) if not benchmark_details.empty else 0.0,
        "coverage_pass_rate": float(benchmark_details["coverage_pass"].mean()) if not benchmark_details.empty else 0.0,
        "semantic_label_match_rate": float(benchmark_details["semantic_label_match_rate"].mean()) if not benchmark_details.empty else 0.0,
        "proposal_surplus_ratio": float((benchmark_details["proposal_surplus"] > 0).mean()) if not benchmark_details.empty else 0.0,
        "semantic_labels_available": uses_yolo,
    }
    return detections, benchmark_details, benchmark


def train_model(run_name: str = "baseline") -> dict:
    created_at = utc_now_iso()
    frame = read_csv(config.FEATURES_PATH) if config.FEATURES_PATH.exists() else build_features()
    has_real_images = (
        frame["image_path"].fillna("").astype(str).map(lambda value: bool(value.strip()) and Path(value).is_file()).any()
        if "image_path" in frame
        else False
    )
    local_detections, local_benchmark_details, local_benchmark = _evaluate_detector(frame, detector="fallback", annotated_dir=config.ANNOTATED_SAMPLES_DIR)
    write_csv(local_detections, config.DETECTIONS_CSV_PATH)
    config.DETECTIONS_JSON_PATH.write_text(json.dumps(local_detections.to_dict(orient="records"), indent=2, default=str), encoding="utf-8")
    write_csv(local_benchmark_details, config.PREDICTIONS_PATH)
    write_csv(local_benchmark_details, config.BENCHMARK_DETAILS_PATH)
    write_json(local_benchmark, config.FPS_BENCHMARK_PATH)

    comparison_payload = {
        "created_at": created_at,
        "local_first": local_benchmark,
        "optional_yolo": None,
        "yolo_ready": False,
        "coverage_gain": 0.0,
        "count_error_delta": 0.0,
        "semantic_label_match_rate": 0.0,
        "promotion_reason": "YOLO was not evaluated on this run.",
        "yolo_promotable": False,
        "benchmark_cases": int(local_benchmark.get("cases", 0)),
    }
    yolo_capabilities = detector_capabilities() if has_real_images else {"yolo_ready": False}
    optional_yolo = "yolo_subprocess" if yolo_capabilities.get("yolo_ready") else None
    if optional_yolo is not None:
        yolo_detections, yolo_details, yolo_benchmark = _evaluate_detector(frame, detector=optional_yolo, annotated_dir=None)
        write_csv(yolo_details, config.YOLO_BENCHMARK_DETAILS_PATH)
        write_json(yolo_benchmark, config.YOLO_BENCHMARK_PATH)
        coverage_gain = float(yolo_benchmark["mean_coverage_iou"] - local_benchmark["mean_coverage_iou"])
        count_error_delta = float(local_benchmark["mean_count_error"] - yolo_benchmark["mean_count_error"])
        semantic_label_match_rate = float(yolo_benchmark.get("semantic_label_match_rate", 0.0))
        yolo_promotable = (
            coverage_gain >= 0.15
            and yolo_benchmark["mean_count_error"] <= local_benchmark["mean_count_error"]
            and semantic_label_match_rate > 0.0
        )
        promotion_reason = (
            "YOLO clearly beat the fallback on the fixed benchmark and is safe to surface as the semantic upgrade path."
            if yolo_promotable
            else "YOLO remains an optional comparison mode because it did not clear the promotion thresholds on the fixed benchmark."
        )
        comparison_payload = {
            "created_at": created_at,
            "local_first": local_benchmark,
            "optional_yolo": yolo_benchmark,
            "yolo_ready": True,
            "coverage_gain": coverage_gain,
            "count_error_delta": count_error_delta,
            "semantic_label_match_rate": semantic_label_match_rate,
            "promotion_reason": promotion_reason,
            "yolo_promotable": bool(yolo_promotable),
            "yolo_detection_rows": int(len(yolo_detections)),
            "benchmark_cases": int(local_benchmark.get("cases", 0)),
        }
    elif config.YOLO_BENCHMARK_PATH.exists():
        config.YOLO_BENCHMARK_PATH.unlink(missing_ok=True)
        config.YOLO_BENCHMARK_DETAILS_PATH.unlink(missing_ok=True)
    write_json(comparison_payload, config.DETECTOR_COMPARISON_PATH)

    config.EXPORT_PLAN_PATH.write_text(
        f"yolo export model={config.YOLO_MODEL_NAME} format=onnx imgsz=640\n",
        encoding="utf-8",
    )
    report = {
        "project": config.PROJECT_NAME,
        "run_name": run_name,
        "created_at": created_at,
        "problem_type": config.PROBLEM_TYPE,
        "rows": int(len(frame)),
        "metrics": local_benchmark,
        "yolo_opt_in_enabled": _yolo_opt_in_enabled(),
        "yolo_runtime_ready": bool(optional_yolo),
        "yolo_promotable": bool(comparison_payload.get("yolo_promotable")),
        "ceiling_note": "The default portfolio story remains a non-semantic saliency-region detector until YOLO is explicitly enabled and compared on the same six benchmark cases.",
    }
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"detector": local_benchmark["detector"], "model_name": config.YOLO_MODEL_NAME, "created_at": report["created_at"]}, config.MODEL_ARTIFACT_PATH)
    write_json(report, config.MODEL_REPORT_PATH)
    append_jsonl(report, config.RUNS_PATH)
    return report


if __name__ == "__main__":
    train_model()
