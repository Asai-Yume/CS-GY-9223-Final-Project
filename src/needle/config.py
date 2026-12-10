"""Project paths and YAML config loading."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
CACHE = ROOT / "cache"
LABEL_CACHE = CACHE / "labels"
REPORTS = ROOT / "reports"
RESULTS = ROOT / "results"


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def datasets_config() -> dict[str, Any]:
    return load_yaml(CONFIGS / "datasets.yaml")


@lru_cache(maxsize=1)
def models_config() -> dict[str, Any]:
    return load_yaml(CONFIGS / "models.yaml")
