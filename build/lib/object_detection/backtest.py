from __future__ import annotations

import pandas as pd

from . import config
from .modeling import train_model
from .util import read_csv, write_csv, write_json


def run_backtest() -> dict:
    if not config.PREDICTIONS_PATH.exists():
        train_model()
    predictions = read_csv(config.PREDICTIONS_PATH)
    target = config.TARGET_COLUMN
    ledger = predictions.copy()
    if target in ledger and "prediction" in ledger:
        if config.PROBLEM_TYPE == "regression":
            ledger["error"] = ledger["prediction"] - ledger[target]
            ledger["absolute_error"] = ledger["error"].abs()
            value_metric = float(ledger["absolute_error"].mean())
        else:
            ledger["correct"] = (ledger["prediction"] == ledger[target]).astype(int)
            value_metric = float(ledger["correct"].mean())
    else:
        value_metric = 0.0
    ledger["bankroll"] = config.BACKTEST_SETTINGS["starting_bankroll"] + ledger.index.to_series() * 0
    write_csv(ledger, config.BACKTEST_LEDGER_PATH)
    curve = ledger[["row_id", "bankroll"]] if "row_id" in ledger else pd.DataFrame({"bankroll": ledger["bankroll"]})
    write_csv(curve, config.BANKROLL_CURVE_PATH)
    summary = {"project": config.PROJECT_NAME, "problem_type": config.PROBLEM_TYPE, "value_metric": value_metric}
    write_json(summary, config.BACKTEST_REPORT_PATH)
    return summary


if __name__ == "__main__":
    run_backtest()
