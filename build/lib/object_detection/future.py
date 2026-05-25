from __future__ import annotations

from . import config
from .features import build_features
from .modeling import train_model
from .util import read_csv, write_csv


def score_upcoming(limit: int = 5):
    if not config.MODEL_ARTIFACT_PATH.exists():
        train_model()
    features = read_csv(config.FEATURES_PATH) if config.FEATURES_PATH.exists() else build_features()
    upcoming = features.head(limit).copy()
    write_csv(upcoming, config.UPCOMING_FEATURES_PATH)
    if config.PREDICTIONS_PATH.exists():
        predictions = read_csv(config.PREDICTIONS_PATH).head(limit)
        upcoming["prediction"] = predictions["prediction"].values[: len(upcoming)]
    else:
        upcoming["prediction"] = 0
    write_csv(upcoming, config.UPCOMING_PREDICTIONS_PATH)
    return upcoming


if __name__ == "__main__":
    score_upcoming()
