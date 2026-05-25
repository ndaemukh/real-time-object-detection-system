from __future__ import annotations

import argparse

from .audit import audit_outputs
from .backtest import run_backtest
from .experiments import run_experiment
from .features import build_features
from .future import score_upcoming
from .ingest import ingest
from .modeling import train_model


def run_all() -> None:
    ingest()
    build_features()
    train_model()
    run_experiment()
    run_backtest()
    score_upcoming()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the ML project pipeline.")
    parser.add_argument(
        "command",
        choices=["ingest", "features", "train", "experiment", "backtest", "future", "audit", "all"],
    )
    parser.add_argument("--preset", default="baseline")
    args = parser.parse_args(argv)

    if args.command == "ingest":
        ingest()
    elif args.command == "features":
        build_features()
    elif args.command == "train":
        train_model()
    elif args.command == "experiment":
        run_experiment(args.preset)
    elif args.command == "backtest":
        run_backtest()
    elif args.command == "future":
        score_upcoming()
    elif args.command == "audit":
        print(audit_outputs())
    elif args.command == "all":
        run_all()


if __name__ == "__main__":
    main()
