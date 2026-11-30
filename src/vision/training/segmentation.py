"""Segmentation loss, metrics, epoch loop and training curves.

Metric conventions (per image, then averaged):

* Dice = 2|P∩T| / (|P| + |T|) and IoU = |P∩T| / |P∪T|.
* When an image has no annotated pneumothorax AND the prediction is empty,
  Dice = IoU = 1 (correct "nothing to segment" answer). A non-empty prediction
  on a negative image scores 0.
* Scores are also reported separately for positive and negative images,
  because ~78% of SIIM-ACR images are negative: a model predicting empty
  masks everywhere would otherwise look good.
* Surface (%) = predicted pixels / image pixels x 100, on the 2-D resized
  image. It is a radiographic surface proportion, never a volume or severity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .engine import _print_progress


class DiceBCELoss(nn.Module):
    """Weighted sum of soft Dice loss and binary cross-entropy on logits.

    BCE gives stable pixel-wise gradients; soft Dice focuses on the overlap of
    the (often tiny) pneumothorax region and limits the effect of the huge
    number of background pixels.
    """

    def __init__(self, dice_weight: float = 0.5, smooth: float = 1.0) -> None:
        super().__init__()
        if not 0 <= dice_weight <= 1:
            raise ValueError("dice_weight must be in [0, 1]")
        if smooth <= 0:
            raise ValueError("smooth must be positive")
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape != targets.shape:
            raise ValueError("Logits and targets must have the same shape")
        logits = logits.float()
        targets = targets.float()
        bce = self.bce(logits, targets)
        probabilities = torch.sigmoid(logits).flatten(1)
        flat_targets = targets.flatten(1)
        intersection = (probabilities * flat_targets).sum(dim=1)
        total = probabilities.sum(dim=1) + flat_targets.sum(dim=1)
        dice = (2 * intersection + self.smooth) / (total + self.smooth)
        dice_loss = 1 - dice.mean()
        return self.dice_weight * dice_loss + (1 - self.dice_weight) * bce


def surface_percent(mask: torch.Tensor | np.ndarray) -> float:
    """Proportion of mask pixels in a 2-D binary mask, in percent."""
    array = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    array = np.squeeze(array)
    if array.ndim != 2 or not array.size:
        raise ValueError("A non-empty 2-D mask is required")
    return float((array > 0).mean() * 100)


class SegmentationMeter:
    """Accumulate per-image overlap statistics over an epoch."""

    def __init__(self, threshold: float = 0.5) -> None:
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        self.threshold = threshold
        self.dice: list[float] = []
        self.iou: list[float] = []
        self.positive: list[bool] = []
        self.predicted_empty: list[bool] = []
        self.true_surface: list[float] = []
        self.predicted_surface: list[float] = []

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        if logits.shape != targets.shape or logits.ndim != 4:
            raise ValueError("Expected logits and targets shaped [batch, 1, height, width]")
        predictions = (torch.sigmoid(logits.detach().float()) >= self.threshold).flatten(1)
        truth = (targets.detach() > 0.5).flatten(1)
        intersection = (predictions & truth).sum(dim=1).double()
        predicted_area = predictions.sum(dim=1).double()
        true_area = truth.sum(dim=1).double()
        union = predicted_area + true_area - intersection
        both_empty = (predicted_area == 0) & (true_area == 0)
        dice = torch.where(
            both_empty,
            torch.ones_like(intersection),
            2 * intersection / (predicted_area + true_area).clamp(min=1),
        )
        iou = torch.where(both_empty, torch.ones_like(intersection), intersection / union.clamp(min=1))
        pixels = predictions.shape[1]
        self.dice.extend(dice.cpu().tolist())
        self.iou.extend(iou.cpu().tolist())
        self.positive.extend((true_area > 0).cpu().tolist())
        self.predicted_empty.extend((predicted_area == 0).cpu().tolist())
        self.true_surface.extend((true_area / pixels * 100).cpu().tolist())
        self.predicted_surface.extend((predicted_area / pixels * 100).cpu().tolist())

    def compute(self) -> dict[str, float]:
        if not self.dice:
            raise ValueError("No predictions were accumulated")
        dice = np.asarray(self.dice)
        iou = np.asarray(self.iou)
        positive = np.asarray(self.positive, dtype=bool)
        empty = np.asarray(self.predicted_empty, dtype=bool)
        true_surface = np.asarray(self.true_surface)
        predicted_surface = np.asarray(self.predicted_surface)

        def mean(values: np.ndarray) -> float:
            return float(values.mean()) if values.size else float("nan")

        return {
            "dice": mean(dice),
            "iou": mean(iou),
            "dice_positive": mean(dice[positive]),
            "iou_positive": mean(iou[positive]),
            # Share of negative images where the model correctly predicts nothing.
            "negative_empty_rate": mean(empty[~positive].astype(float)),
            # Share of positive images where the model finds at least one pixel.
            "positive_detected_rate": mean((~empty[positive]).astype(float)),
            "surface_mae": mean(np.abs(predicted_surface - true_surface)),
            "images": int(dice.size),
            "positive_images": int(positive.sum()),
        }


def run_segmentation_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    threshold: float,
    optimizer: torch.optim.Optimizer | None = None,
    use_amp: bool = False,
    show_progress: bool = False,
    progress_description: str | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Train (when an optimizer is given) or evaluate the model for one epoch."""
    training = optimizer is not None
    model.train(training)
    meter = SegmentationMeter(threshold)
    total_loss = 0.0
    processed_samples = 0
    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    description = progress_description or ("Train" if training else "Validation")
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    for batch_index, batch in enumerate(loader, start=1):
        if batch_index > total_batches:
            break
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True).float()
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
            loss = criterion(logits.float(), targets)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        batch_size = images.shape[0]
        total_loss += float(loss.detach()) * batch_size
        processed_samples += batch_size
        meter.update(logits, targets)
        if show_progress:
            _print_progress(description, batch_index, total_batches, total_loss / processed_samples)

    metrics = meter.compute()
    metrics["loss"] = total_loss / processed_samples
    return metrics


def save_segmentation_history(
    history: list[dict[str, Any]], json_path: str | Path, figure_path: str | Path
) -> None:
    json_destination = Path(json_path)
    figure_destination = Path(figure_path)
    json_destination.parent.mkdir(parents=True, exist_ok=True)
    figure_destination.parent.mkdir(parents=True, exist_ok=True)
    json_destination.write_text(json.dumps(history, indent=2), encoding="utf-8")

    epochs = [entry["epoch"] for entry in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [entry["train"]["loss"] for entry in history], label="train")
    axes[0].plot(epochs, [entry["validation"]["loss"] for entry in history], label="validation")
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Dice + BCE")
    axes[0].legend()
    for key, label in (
        ("dice", "Dice (all)"),
        ("dice_positive", "Dice (positive)"),
        ("iou_positive", "IoU (positive)"),
        ("negative_empty_rate", "Empty on negatives"),
    ):
        axes[1].plot(epochs, [entry["validation"][key] for entry in history], label=label)
    axes[1].set(xlabel="Epoch", ylabel="Score", title="Validation metrics", ylim=(0, 1))
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(figure_destination, dpi=150)
    plt.close(figure)
