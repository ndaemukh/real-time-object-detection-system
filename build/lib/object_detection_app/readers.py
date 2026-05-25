from __future__ import annotations

import pandas as pd

from object_detection import config


def read_predictions() -> pd.DataFrame:
    if not config.PREDICTIONS_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(config.PREDICTIONS_PATH)


def read_upcoming_predictions() -> pd.DataFrame:
    if not config.UPCOMING_PREDICTIONS_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(config.UPCOMING_PREDICTIONS_PATH)
