from __future__ import annotations

from object_detection.backtest import run_backtest
from object_detection.features import build_features
from object_detection.future import score_upcoming
from object_detection.ingest import ingest
from object_detection.modeling import train_model


def refresh_pipeline() -> dict:
    ingest()
    build_features()
    report = train_model()
    backtest = run_backtest()
    upcoming = score_upcoming()
    return {"report": report, "backtest": backtest, "upcoming_rows": len(upcoming)}
