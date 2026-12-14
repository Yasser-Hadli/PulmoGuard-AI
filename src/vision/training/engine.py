"""Reusable classification training and metric functions."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def binary_metrics(
    labels: Iterable[float], probabilities: Iterable[float], threshold: float
) -> dict[str, float]:
    y_true = np.asarray(list(labels), dtype=np.int64)
    y_probability = np.asarray(list(probabilities), dtype=np.float64)
    if y_true.size == 0 or y_probability.size != y_true.size:
        raise ValueError("Labels and probabilities must be non-empty and aligned")
    y_pred = (y_probability >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    accuracy = float((y_pred == y_true).mean())
    specificity = float(tn / (tn + fp)) if tn + fp else 0.0
    roc_auc = float(roc_auc_score(y_true, y_probability)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "accuracy": accuracy,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": specificity,
        "roc_auc": roc_auc,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def _print_progress(
    description: str,
    current_batch: int,
    total_batches: int,
    running_loss: float,
) -> None:
    """Render one in-place terminal progress line without extra dependencies."""
    width = 30
    ratio = current_batch / total_batches if total_batches else 1.0
    filled = min(width, round(width * ratio))
    bar = "#" * filled + "-" * (width - filled)
    print(
        f"\r{description:<14} [{bar}] {ratio:6.1%} "
        f"batch {current_batch}/{total_batches} loss={running_loss:.4f}",
        end="\n" if current_batch >= total_batches else "",
        flush=True,
    )


def run_epoch(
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
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    labels: list[float] = []
    probabilities: list[float] = []
    processed_samples = 0
    total_batches = len(loader)
    description = progress_description or ("Train" if training else "Validation")
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    for batch_index, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True).float()
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, targets)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        batch_size = images.shape[0]
        total_loss += float(loss.detach()) * batch_size
        processed_samples += batch_size
        labels.extend(targets.detach().cpu().tolist())
        probabilities.extend(torch.sigmoid(logits.detach()).cpu().tolist())
        if show_progress:
            _print_progress(
                description,
                batch_index,
                total_batches,
                total_loss / processed_samples,
            )

    metrics = binary_metrics(labels, probabilities, threshold)
    metrics["loss"] = total_loss / len(labels)
    return metrics


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    validation_metrics: dict[str, float],
    config: dict[str, Any],
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "validation_metrics": validation_metrics,
            "config": config,
        },
        destination,
    )


def save_history(
    history: list[dict[str, Any]], json_path: str | Path, figure_path: str | Path
) -> None:
    json_destination = Path(json_path)
    figure_destination = Path(figure_path)
    json_destination.parent.mkdir(parents=True, exist_ok=True)
    figure_destination.parent.mkdir(parents=True, exist_ok=True)
    json_destination.write_text(json.dumps(history, indent=2), encoding="utf-8")

    epochs = [entry["epoch"] for entry in history]
    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].plot(
        epochs, [entry["train"]["loss"] for entry in history], label="train"
    )
    axes[0, 0].plot(
        epochs,
        [entry["validation"]["loss"] for entry in history],
        label="validation",
    )
    axes[0, 0].set(xlabel="Époque", ylabel="Loss", title="Binary cross-entropy")
    axes[0, 0].legend()
    for metric, label in (("roc_auc", "ROC-AUC"), ("f1", "F1"), ("recall", "Recall")):
        axes[0, 1].plot(
            epochs,
            [entry["validation"][metric] for entry in history],
            label=label,
        )
    axes[0, 1].set(xlabel="Époque", ylabel="Score", title="Validation")
    axes[0, 1].legend()
    axes[1, 0].plot(
        epochs,
        [entry["train"]["roc_auc"] for entry in history],
        label="train ROC-AUC",
    )
    axes[1, 0].plot(
        epochs,
        [entry["validation"]["roc_auc"] for entry in history],
        label="validation ROC-AUC",
    )
    axes[1, 0].set(xlabel="Époque", ylabel="ROC-AUC", title="Écart train/validation")
    axes[1, 0].legend()
    learning_rates = [float(entry.get("learning_rate", 0.0)) for entry in history]
    axes[1, 1].plot(epochs, learning_rates, label="learning rate")
    axes[1, 1].set(xlabel="Époque", ylabel="Learning rate", title="Scheduler")
    if all(value > 0 for value in learning_rates):
        axes[1, 1].set_yscale("log")
    axes[1, 1].legend()
    for axis in axes.ravel():
        axis.grid(alpha=0.2)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    figure.tight_layout()
    figure.savefig(figure_destination, dpi=150)
    plt.close(figure)
