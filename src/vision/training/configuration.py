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
    freeze_epochs = int(raw["training"].get("freeze_backbone_epochs", 0))
    if freeze_epochs < 0 or freeze_epochs >= int(raw["training"]["epochs"]):
        raise ValueError("freeze_backbone_epochs must be in [0, epochs)")
    if freeze_epochs and not bool(raw["model"].get("freeze_backbone", False)):
        raise ValueError("freeze_backbone must be true when freeze epochs are requested")
    threshold = float(raw["training"]["decision_threshold"])
    if not 0 < threshold < 1:
        raise ValueError("decision_threshold must be between 0 and 1")
    scheduler = raw["training"].get("scheduler")
    if scheduler is not None:
        if scheduler.get("name") != "reduce_on_plateau":
            raise ValueError("Only the reduce_on_plateau scheduler is supported")
        if not 0 < float(scheduler.get("factor", 0)) < 1:
            raise ValueError("scheduler factor must be between 0 and 1")
        if int(scheduler.get("patience", -1)) < 0:
            raise ValueError("scheduler patience must be non-negative")
    return ClassificationConfig(raw=raw, source=source)


@dataclass(frozen=True)
class SegmentationConfig(ClassificationConfig):
    """Same sections as the classification config, validated for segmentation."""


def load_segmentation_config(path: str | Path) -> SegmentationConfig:
    source = Path(path)
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Segmentation config must be a YAML mapping")
    required = {"seed", "model", "data", "training", "outputs"}
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Missing configuration sections: {sorted(missing)}")
    if int(raw["training"]["epochs"]) <= 0:
        raise ValueError("epochs must be positive")
    if int(raw["data"]["batch_size"]) <= 0:
        raise ValueError("batch_size must be positive")
    image_size = int(raw["data"]["image_size"])
    if image_size <= 0 or image_size % 32:
        raise ValueError("image_size must be a positive multiple of 32 for the U-Net")
    threshold = float(raw["training"]["mask_threshold"])
    if not 0 < threshold < 1:
        raise ValueError("mask_threshold must be between 0 and 1")
    dice_weight = float(raw["training"]["dice_weight"])
    if not 0 <= dice_weight <= 1:
        raise ValueError("dice_weight must be between 0 and 1")
    if str(raw["training"]["monitor"]) not in {
        "dice",
        "iou",
        "dice_positive",
        "iou_positive",
    }:
        raise ValueError("monitor must be dice, iou, dice_positive or iou_positive")
    return SegmentationConfig(raw=raw, source=source)
