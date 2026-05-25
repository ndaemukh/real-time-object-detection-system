from object_detection import config
from object_detection.features import build_features
from object_detection.ingest import ingest
from object_detection.modeling import train_model
from object_detection.util import read_csv
import json


def test_pipeline_writes_object_detection_artifacts():
    ingest()
    features = build_features()
    report = train_model()

    assert not features.empty
    assert report["metrics"]["images"] >= 1
    for path in [
        config.PREDICTIONS_PATH,
        config.DETECTIONS_CSV_PATH,
        config.DETECTIONS_JSON_PATH,
        config.FPS_BENCHMARK_PATH,
        config.BENCHMARK_DETAILS_PATH,
        config.DETECTOR_COMPARISON_PATH,
        config.EXPORT_PLAN_PATH,
        config.MODEL_ARTIFACT_PATH,
    ]:
        assert path.exists()

    predictions = read_csv(config.PREDICTIONS_PATH)
    assert {"case_id", "count_error", "coverage_iou", "detector_mode"}.issubset(predictions.columns)
    assert int(len(predictions)) >= 6
    assert "mean_count_error" in report["metrics"]
    assert "coverage_pass_rate" in report["metrics"]
    assert "semantic_label_match_rate" in predictions.columns
    comparison = json.loads(config.DETECTOR_COMPARISON_PATH.read_text(encoding="utf-8"))
    assert {"yolo_ready", "coverage_gain", "count_error_delta", "semantic_label_match_rate", "promotion_reason", "yolo_promotable"}.issubset(comparison)
