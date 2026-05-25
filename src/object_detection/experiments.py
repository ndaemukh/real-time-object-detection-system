from __future__ import annotations

from .experiment_registry import register_experiment
from .modeling import train_model


def run_experiment(preset: str = "baseline") -> dict:
    report = train_model(run_name=preset)
    return register_experiment(preset, {"report": report})


if __name__ == "__main__":
    run_experiment()
