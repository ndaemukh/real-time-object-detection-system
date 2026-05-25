from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import config
from .util import ensure_dirs, read_csv, write_csv


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _load_benchmark_manifest() -> dict[str, dict]:
    if not config.BENCHMARK_MANIFEST_PATH.exists():
        return {}
    payload = json.loads(config.BENCHMARK_MANIFEST_PATH.read_text(encoding="utf-8"))
    return payload.get("images", {})


def _image_stats(path: Path) -> dict[str, float | str | int]:
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((320, 320))
        array = np.asarray(rgb, dtype=np.float32)
        gray = array.mean(axis=2)
        edge_density = float(((np.abs(np.diff(gray, axis=1)) > 22).mean() + (np.abs(np.diff(gray, axis=0)) > 22).mean()) / 2)
        return {
            "image_width": float(image.width),
            "image_height": float(image.height),
            "brightness": float(gray.mean() / 255),
            "contrast": float(gray.std() / 255),
            "edge_density": edge_density,
            "object_count": max(1, int(round(edge_density * 10))),
            "primary_label": "unknown",
        }


def _scan_images(root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    benchmark_manifest = _load_benchmark_manifest()
    if not root.exists():
        return pd.DataFrame()
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            stats = _image_stats(path)
        except Exception:
            continue
        benchmark = benchmark_manifest.get(path.name, {})
        rows.append(
            {
                "image_id": f"image-{len(rows) + 1:05d}",
                "image_path": str(path),
                "source_filename": path.name,
                "focus_count": int(benchmark.get("focus_count", stats["object_count"])),
                "focus_summary": benchmark.get("focus_summary", ""),
                **stats,
            }
        )
        rows[-1]["object_count"] = rows[-1]["focus_count"]
    return pd.DataFrame(rows)


def sample_source_data(rows: int = 36, seed: int = 23) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = ["person", "car", "bottle", "box", "chair"]
    output = []
    for index in range(rows):
        width = int(rng.choice([640, 800, 1024, 1280, 1920]))
        height = int(rng.choice([480, 600, 720, 1080]))
        edge_density = float(np.clip(rng.normal(0.26, 0.09), 0.05, 0.62))
        output.append(
            {
                "image_id": f"sample-{index:04d}",
                "image_path": "",
                "source_filename": f"sample_frame_{index:04d}.jpg",
                "image_width": width,
                "image_height": height,
                "brightness": float(np.clip(rng.normal(0.52, 0.14), 0.05, 0.95)),
                "contrast": float(np.clip(rng.normal(0.22, 0.08), 0.03, 0.75)),
                "edge_density": edge_density,
                "object_count": int(max(1, round(edge_density * 14 + rng.normal(0, 1)))),
                "primary_label": str(rng.choice(labels)),
            }
        )
    return pd.DataFrame(output)


def ingest(source_path: str | None = None) -> pd.DataFrame:
    ensure_dirs(config.DATA_DIRECTORIES)
    if source_path is not None:
        raw = read_csv(config.PROJECT_ROOT / pd.io.common.stringify_path(source_path))
    else:
        scanned = _scan_images(config.IMAGE_RAW_DIR)
        if not scanned.empty:
            raw = scanned
        elif config.RAW_SOURCE_PATH.exists():
            existing = read_csv(config.RAW_SOURCE_PATH)
            raw = existing if {"image_id", "object_count"}.issubset(existing.columns) else sample_source_data()
        else:
            raw = sample_source_data()
    cleaned = raw.drop_duplicates(subset=["image_id"]).reset_index(drop=True)
    write_csv(cleaned, config.CLEANED_DATA_PATH)
    if not config.RAW_SOURCE_PATH.exists():
        write_csv(raw, config.RAW_SOURCE_PATH)
    return cleaned


if __name__ == "__main__":
    ingest()
