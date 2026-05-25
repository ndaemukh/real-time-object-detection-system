# Data Layout

This folder follows the reusable ML lab structure for Real-Time Object Detection System.

- `raw/` stores source files, including `source_data.csv`.
- `warehouse/tables/` stores cleaned data, features, predictions, and upcoming predictions.
- `models/runs.jsonl` stores training run metadata.
- `models/experiment_registry.jsonl` stores experiment metadata.
- `models/artifacts/` stores trained `.joblib` models.
- `models/experiments/` stores research outputs.
- `backtests/` stores business validation ledgers, curves, and reports.
- `research/`, `logs/`, and `samples/` store supporting project work.

Do not commit generated model artifacts or backtest outputs unless they are intentional examples.
