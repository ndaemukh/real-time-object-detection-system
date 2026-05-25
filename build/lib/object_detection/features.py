from __future__ import annotations

import pandas as pd

from . import config
from .ingest import ingest
from .util import coerce_numeric, read_csv, write_csv


def build_features() -> pd.DataFrame:
    cleaned = read_csv(config.CLEANED_DATA_PATH) if config.CLEANED_DATA_PATH.exists() else ingest()
    features = cleaned.copy()
    if {"image_width", "image_height"}.issubset(features.columns):
        width = pd.to_numeric(features["image_width"], errors="coerce")
        height = pd.to_numeric(features["image_height"], errors="coerce").replace(0, 1)
        features["image_area"] = width * height
        features["aspect_ratio"] = width / height
    if {"edge_density", "contrast"}.issubset(features.columns):
        features["scene_complexity"] = pd.to_numeric(features["edge_density"], errors="coerce") * pd.to_numeric(
            features["contrast"], errors="coerce"
        )
    features = coerce_numeric(features, exclude=[config.TARGET_COLUMN, *config.ID_COLUMNS])
    features = features.drop(columns=[column for column in config.BANNED_LEAKAGE_COLUMNS if column in features], errors="ignore")
    if "row_id" not in features.columns:
        features.insert(0, "row_id", range(1, len(features) + 1))
    write_csv(features, config.FEATURES_PATH)
    return features


if __name__ == "__main__":
    build_features()
