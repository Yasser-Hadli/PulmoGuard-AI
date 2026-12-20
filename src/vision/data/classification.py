"""Classification-specific split statistics and DataLoader construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..config import VisionPaths
from .dataloaders import make_loader
from .datasets import load_splits


@dataclass(frozen=True)
class ClassBalance:
    positive: int
    negative: int

    @property
    def positive_fraction(self) -> float:
        total = self.positive + self.negative
        return self.positive / total if total else 0.0

    @property
    def positive_weight(self) -> float:
        if self.positive == 0:
            raise ValueError("Training split contains no positive examples")
        return self.negative / self.positive


@dataclass(frozen=True)
class ClassificationLoaders:
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    balance: ClassBalance


def training_class_balance(paths: VisionPaths) -> ClassBalance:
    train = load_splits(paths.splits_dir)["train"]
    positive = int((train.positive == "True").sum())
    negative = int((train.positive == "False").sum())
    if positive + negative != len(train):
        raise ValueError("Training split contains invalid labels")
    return ClassBalance(positive=positive, negative=negative)


def build_classification_loaders(
    paths: VisionPaths,
    *,
    batch_size: int,
    image_size: int,
    num_workers: int,
    seed: int,
    augment: bool = True,
    augmentation: dict[str, object] | None = None,
    train_manifest: Path | None = None,
) -> ClassificationLoaders:
    common = {
        "paths": paths,
        "batch_size": batch_size,
        "size": image_size,
        "num_workers": num_workers,
        "seed": seed,
    }
    train = make_loader(
        "train",
        "classification",
        augment=augment,
        augmentation=augmentation,
        train_manifest=train_manifest,
        shuffle=True,
        **common,
    )
    validation = make_loader(
        "val", "classification", augment=False, shuffle=False, **common
    )
    test = make_loader(
        "test", "classification", augment=False, shuffle=False, **common
    )
    # An exported train set may hold a different share of positives (V7b);
    # weight the loss with the images actually trained on.
    balance = (
        training_class_balance(paths)
        if train_manifest is None
        else manifest_class_balance(train.dataset.rows.positive)
    )
    return ClassificationLoaders(
        train=train,
        validation=validation,
        test=test,
        balance=balance,
    )


def manifest_class_balance(labels) -> ClassBalance:
    labels = labels.astype(str)
    positive = int(labels.eq("True").sum())
    negative = int(labels.eq("False").sum())
    if positive + negative != len(labels):
        raise ValueError("Exported train manifest contains invalid labels")
    return ClassBalance(positive=positive, negative=negative)


def positive_weight_tensor(balance: ClassBalance, device: torch.device) -> torch.Tensor:
    return torch.tensor([balance.positive_weight], dtype=torch.float32, device=device)
