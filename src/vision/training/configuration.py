"""Validated YAML configuration for classification training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ClassificationConfig:
    raw: dict[str, Any]
    source: Path

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def model(self) -> dict[str, Any]:
        return self.raw["model"]

    @property
    def data(self) -> dict[str, Any]:
        return self.raw["data"]

    @property
    def training(self) -> dict[str, Any]:
        return self.raw["training"]

    @property
    def outputs(self) -> dict[str, Any]:
        return self.raw["outputs"]


def load_classification_config(path: str | Path) -> ClassificationConfig:
    source = Path(path)
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Classification config must be a YAML mapping")
    required = {"seed", "model", "data", "training", "outputs"}
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Missing configuration sections: {sorted(missing)}")
    if int(raw["training"]["epochs"]) <= 0:
        raise ValueError("epochs must be positive")
    if int(raw["data"]["batch_size"]) <= 0:
        raise ValueError("batch_size must be positive")
    threshold = float(raw["training"]["decision_threshold"])
    if not 0 < threshold < 1:
        raise ValueError("decision_threshold must be between 0 and 1")
    return ClassificationConfig(raw=raw, source=source)
