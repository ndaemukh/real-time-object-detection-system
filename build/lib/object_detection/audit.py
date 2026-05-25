from __future__ import annotations

from . import config


def audit_outputs() -> dict[str, bool]:
    checks = {
        "cleaned_data": config.CLEANED_DATA_PATH.exists(),
        "features": config.FEATURES_PATH.exists(),
        "predictions": config.PREDICTIONS_PATH.exists(),
        "model_artifact": config.MODEL_ARTIFACT_PATH.exists(),
        "runs": config.RUNS_PATH.exists(),
    }
    return checks


if __name__ == "__main__":
    print(audit_outputs())
