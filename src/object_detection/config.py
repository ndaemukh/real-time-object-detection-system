from __future__ import annotations

from pathlib import Path

PROJECT_NAME = "Real-Time Object Detection System"
PACKAGE_NAME = "object_detection"
PROBLEM_TYPE = "detection"
TARGET_COLUMN = "object_count"
ID_COLUMNS: list[str] = ["image_id", "image_path", "source_filename"]
BANNED_LEAKAGE_COLUMNS: list[str] = ["prediction", "predicted_value", "actual_value"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
TABLES_DIR = WAREHOUSE_DIR / "tables"
MODELS_DIR = DATA_DIR / "models"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
EXPERIMENTS_DIR = MODELS_DIR / "experiments"
BACKTESTS_DIR = DATA_DIR / "backtests"
BET_LEDGERS_DIR = BACKTESTS_DIR / "bet_ledgers"
BANKROLL_CURVES_DIR = BACKTESTS_DIR / "bankroll_curves"
BACKTEST_REPORTS_DIR = BACKTESTS_DIR / "reports"
RESEARCH_DIR = DATA_DIR / "research"
LOGS_DIR = DATA_DIR / "logs"
SAMPLES_DIR = DATA_DIR / "samples"
TMP_DIR = DATA_DIR / "tmp"

RAW_SOURCE_PATH = RAW_DIR / "source_data.csv"
IMAGE_RAW_DIR = RAW_DIR / "images"
YOLO_MODEL_NAME = "yolov8n.pt"
MAX_FALLBACK_PROPOSALS = 4
CLEANED_DATA_PATH = TABLES_DIR / "cleaned_data.csv"
FEATURES_PATH = TABLES_DIR / "features.csv"
PREDICTIONS_PATH = TABLES_DIR / "predictions.csv"
UPCOMING_FEATURES_PATH = TABLES_DIR / "upcoming_features.csv"
UPCOMING_PREDICTIONS_PATH = TABLES_DIR / "upcoming_predictions.csv"
RUNS_PATH = MODELS_DIR / "runs.jsonl"
EXPERIMENT_REGISTRY_PATH = MODELS_DIR / "experiment_registry.jsonl"
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "model.joblib"
MODEL_REPORT_PATH = EXPERIMENTS_DIR / "model_report.json"
DETECTIONS_CSV_PATH = EXPERIMENTS_DIR / "detections.csv"
DETECTIONS_JSON_PATH = EXPERIMENTS_DIR / "detections.json"
FPS_BENCHMARK_PATH = EXPERIMENTS_DIR / "fps_benchmark.json"
BENCHMARK_DETAILS_PATH = EXPERIMENTS_DIR / "benchmark_details.csv"
YOLO_BENCHMARK_PATH = EXPERIMENTS_DIR / "yolo_benchmark.json"
YOLO_BENCHMARK_DETAILS_PATH = EXPERIMENTS_DIR / "yolo_benchmark_details.csv"
DETECTOR_COMPARISON_PATH = EXPERIMENTS_DIR / "detector_comparison.json"
EXPORT_PLAN_PATH = EXPERIMENTS_DIR / "onnx_export_command.txt"
BENCHMARK_MANIFEST_PATH = RESEARCH_DIR / "benchmark_manifest.json"
ANNOTATED_SAMPLES_DIR = SAMPLES_DIR / "annotated"
BACKTEST_LEDGER_PATH = BET_LEDGERS_DIR / "ledger.csv"
BANKROLL_CURVE_PATH = BANKROLL_CURVES_DIR / "bankroll_curve.csv"
BACKTEST_REPORT_PATH = BACKTEST_REPORTS_DIR / "summary.json"

DATA_DIRECTORIES = [
    RAW_DIR,
    IMAGE_RAW_DIR,
    TABLES_DIR,
    ARTIFACTS_DIR,
    EXPERIMENTS_DIR,
    BET_LEDGERS_DIR,
    BANKROLL_CURVES_DIR,
    BACKTEST_REPORTS_DIR,
    RESEARCH_DIR,
    LOGS_DIR,
    TMP_DIR,
    SAMPLES_DIR,
    ANNOTATED_SAMPLES_DIR,
]

BACKTEST_SETTINGS = {
    "starting_bankroll": 1000.0,
    "unit_size": 10.0,
    "decision_threshold": 0.5,
}
