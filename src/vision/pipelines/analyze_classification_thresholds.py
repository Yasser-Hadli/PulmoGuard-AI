"""Analyze decision thresholds on validation predictions and generate figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from ..config import VisionPaths
from ..data.classification import build_classification_loaders
from ..models import build_classifier
from ..training.configuration import load_classification_config
from ..training.engine import select_device
from ..validation.thresholds import build_threshold_table, select_threshold


COLORS = {
    "blue": "#4472C4",
    "orange": "#ED7D31",
    "green": "#70AD47",
    "purple": "#8064A2",
    "gray": "#7F7F7F",
}


def _collect_validation_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> pd.DataFrame:
    model.eval()
    image_ids: list[str] = []
    labels: list[float] = []
    probabilities: list[float] = []
    total_batches = len(loader)
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            images = batch["image"].to(device, non_blocking=True)
            logits = model(images)
            batch_probabilities = torch.sigmoid(logits).cpu().tolist()
            image_ids.extend(str(value) for value in batch["ImageId"])
            labels.extend(batch["target"].float().cpu().tolist())
            probabilities.extend(batch_probabilities)
            ratio = batch_index / total_batches if total_batches else 1.0
            width = 30
            filled = min(width, round(width * ratio))
            bar = "#" * filled + "-" * (width - filled)
            print(
                f"\rValidation [{bar}] {ratio:6.1%} "
                f"batch {batch_index}/{total_batches}",
                end="\n" if batch_index >= total_batches else "",
                flush=True,
            )
    return pd.DataFrame(
        {"ImageId": image_ids, "label": labels, "probability": probabilities}
    )


def _style_axis(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(alpha=0.2)


def _save_roc_curve(
    labels: np.ndarray,
    probabilities: np.ndarray,
    selected: pd.Series,
    output: Path,
) -> float:
    fpr, tpr, _ = roc_curve(labels, probabilities)
    auc = float(roc_auc_score(labels, probabilities))
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.plot(
        fpr,
        tpr,
        color=COLORS["blue"],
        linewidth=2,
        label=f"ROC-AUC = {auc:.3f}",
    )
    axis.plot(
        [0, 1],
        [0, 1],
        color=COLORS["gray"],
        linestyle="--",
        label="Hasard",
    )
    axis.scatter(
        1 - float(selected.specificity),
        float(selected.recall),
        color=COLORS["orange"],
        s=70,
        zorder=3,
        label=f"Seuil sélectionné = {float(selected.threshold):.2f}",
    )
    axis.set(
        title="Courbe ROC sur la validation",
        xlabel="Taux de faux positifs (1 - spécificité)",
        ylabel="Sensibilité / recall",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.legend(loc="lower right")
    _style_axis(axis)
    figure.tight_layout()
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return auc


def _save_precision_recall_curve(
    labels: np.ndarray,
    probabilities: np.ndarray,
    selected: pd.Series,
    output: Path,
) -> float:
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    average_precision = float(average_precision_score(labels, probabilities))
    prevalence = float(labels.mean())
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.plot(
        recall,
        precision,
        color=COLORS["green"],
        linewidth=2,
        label=f"Average precision = {average_precision:.3f}",
    )
    axis.axhline(
        prevalence,
        color=COLORS["gray"],
        linestyle="--",
        label=f"Prévalence = {prevalence:.3f}",
    )
    axis.scatter(
        float(selected.recall),
        float(selected.precision),
        color=COLORS["orange"],
        s=70,
        zorder=3,
        label=f"Seuil sélectionné = {float(selected.threshold):.2f}",
    )
    axis.set(
        title="Courbe précision-recall sur la validation",
        xlabel="Recall / sensibilité",
        ylabel="Précision",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.legend(loc="lower left")
    _style_axis(axis)
    figure.tight_layout()
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return average_precision


def _save_threshold_tradeoffs(
    table: pd.DataFrame, selected: pd.Series, output: Path
) -> None:
    figure, axis = plt.subplots(figsize=(10, 6))
    for column, label, color, linestyle in (
        ("recall", "Recall", COLORS["blue"], "-"),
        ("specificity", "Spécificité", COLORS["orange"], "--"),
        ("precision", "Précision", COLORS["green"], "-."),
        ("f1", "F1-score", COLORS["purple"], ":"),
    ):
        axis.plot(
            table.threshold,
            table[column],
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=2,
        )
    axis.axvline(
        float(selected.threshold),
        color="#222222",
        linewidth=1.5,
        label=f"Seuil sélectionné = {float(selected.threshold):.2f}",
    )
    axis.set(
        title="Compromis des métriques selon le seuil — validation",
        xlabel="Seuil de décision",
        ylabel="Score",
        xlim=(float(table.threshold.min()), float(table.threshold.max())),
        ylim=(0, 1.02),
    )
    axis.legend(ncol=2, loc="lower center")
    _style_axis(axis)
    figure.tight_layout()
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _save_confusion_matrix(selected: pd.Series, output: Path) -> None:
    matrix = np.asarray(
        [
            [int(selected.true_negative), int(selected.false_positive)],
            [int(selected.false_negative), int(selected.true_positive)],
        ]
    )
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                fontsize=14,
                color=(
                    "white"
                    if matrix[row, column] > matrix.max() / 2
                    else "#222222"
                ),
            )
    axis.set_xticks([0, 1], labels=["Prédit négatif", "Prédit positif"])
    axis.set_yticks([0, 1], labels=["Réel négatif", "Réel positif"])
    axis.set_title(
        f"Matrice de confusion — validation, seuil {float(selected.threshold):.2f}"
    )
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _serializable_metrics(selected: pd.Series) -> dict[str, float | int]:
    result: dict[str, float | int] = {}
    for key, value in selected.to_dict().items():
        if isinstance(value, (int, np.integer)):
            result[key] = int(value)
        else:
            result[key] = float(value)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/classification.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--output-dir",
        default="artifacts/vision/classification/threshold_analysis",
    )
    parser.add_argument(
        "--selection-metric",
        choices=("f1", "youden_j"),
        default="f1",
        help="Validation metric maximized when --minimum-recall is omitted.",
    )
    parser.add_argument(
        "--minimum-recall",
        type=float,
        default=None,
        help="Optional recall constraint; selects the most specific eligible threshold.",
    )
    parser.add_argument(
        "--observed-thresholds", action="store_true",
        help="Include observed validation scores as candidates alongside the default grid.",
    )
    args = parser.parse_args()

    config = load_classification_config(args.config)
    checkpoint_path = Path(args.checkpoint or config.outputs["checkpoint"])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = select_device()
    print(f"Chargement du checkpoint : {checkpoint_path}", flush=True)
    checkpoint: dict[str, Any] = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model = build_classifier(
        str(config.model["name"]),
        pretrained=False,
        input_strategy=str(config.model["input_strategy"]),
        dropout=float(config.model["dropout"]),
        freeze_backbone=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    paths = VisionPaths.from_env()
    paths.require_inputs()
    loaders = build_classification_loaders(
        paths,
        batch_size=int(config.data["batch_size"]),
        image_size=int(config.data["image_size"]),
        num_workers=int(config.data["num_workers"]),
        seed=config.seed,
        augment=False,
    )
    predictions = _collect_validation_predictions(model, loaders.validation, device)
    predictions.to_csv(output_dir / "validation_predictions.csv", index=False)

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    if args.observed_thresholds:
        observed = predictions.probability.to_numpy()
        observed = observed[(observed > 0) & (observed < 1)]
        thresholds = np.union1d(thresholds, observed)
    table = build_threshold_table(
        predictions.label,
        predictions.probability,
        thresholds,
    )
    table.to_csv(output_dir / "threshold_metrics.csv", index=False)
    selected = select_threshold(
        table,
        metric=args.selection_metric,
        minimum_recall=args.minimum_recall,
    )
    labels = predictions.label.to_numpy(dtype=np.int64)
    probabilities = predictions.probability.to_numpy(dtype=np.float64)
    roc_auc = _save_roc_curve(
        labels, probabilities, selected, output_dir / "roc_curve.png"
    )
    average_precision = _save_precision_recall_curve(
        labels,
        probabilities,
        selected,
        output_dir / "precision_recall_curve.png",
    )
    _save_threshold_tradeoffs(
        table, selected, output_dir / "threshold_tradeoffs.png"
    )
    _save_confusion_matrix(selected, output_dir / "confusion_matrix.png")

    selection_rule = (
        f"minimum_recall={args.minimum_recall}"
        if args.minimum_recall is not None
        else f"maximize_{args.selection_metric}"
    )
    report = {
        "split": "validation",
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "device": device.type,
        "selection_rule": selection_rule,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "selected": _serializable_metrics(selected),
    }
    (output_dir / "selected_threshold.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Analyse enregistrée dans {output_dir}")


if __name__ == "__main__":
    main()
