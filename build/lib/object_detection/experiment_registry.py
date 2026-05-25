from __future__ import annotations

from . import config
from .util import append_jsonl, read_jsonl, utc_now_iso


def register_experiment(name: str, payload: dict) -> dict:
    record = {"name": name, "created_at": utc_now_iso(), **payload}
    append_jsonl(record, config.EXPERIMENT_REGISTRY_PATH)
    return record


def list_experiments() -> list[dict]:
    return read_jsonl(config.EXPERIMENT_REGISTRY_PATH)
