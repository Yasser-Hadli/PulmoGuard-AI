"""Threshold metrics and selection rules for binary classification validation."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def build_threshold_table(
    labels: Iterable[float],
    probabilities: Iterable[float],
    thresholds: Iterable[float],
) -> pd.DataFrame:
    """Calculate threshold-dependent metrics from fixed validation predictions."""
    y_true = np.asarray(list(labels), dtype=np.int64)
    y_probability = np.asarray(list(probabilities), dtype=np.float64)
    values = np.asarray(list(thresholds), dtype=np.float64)
    if y_true.size == 0 or y_probability.size != y_true.size:
        raise ValueError("Labels and probabilities must be non-empty and aligned")
    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("Labels must be binary")
    if not np.isfinite(y_probability).all() or not np.logical_and(
        y_probability >= 0, y_probability <= 1
    ).all():
        raise ValueError("Probabilities must be finite values in [0, 1]")
    if values.size == 0 or not np.isfinite(values).all() or not np.logical_and(
        values > 0, values < 1
    ).all():
        raise ValueError("Thresholds must be finite values strictly between 0 and 1")

    rows: list[dict[str, float | int]] = []
    for threshold in values:
        predictions = (y_probability >= threshold).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).ravel()
        accuracy = (tp + tn) / y_true.size
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        rows.append(
            {
                "threshold": float(threshold),
                "accuracy": float(accuracy),
                "precision": float(precision),
                "recall": float(recall),
                "specificity": float(specificity),
                "f1": float(f1),
                "balanced_accuracy": float((recall + specificity) / 2),
                "youden_j": float(recall + specificity - 1),
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
                "predicted_positive": int(tp + fp),
            }
        )
    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)


def select_threshold(
    table: pd.DataFrame,
    *,
    metric: str = "f1",
    minimum_recall: float | None = None,
) -> pd.Series:
    """Select a validation threshold without consulting the test split."""
    required = {"threshold", "f1", "youden_j", "recall", "specificity"}
    if table.empty or not required.issubset(table.columns):
        raise ValueError("Threshold table is empty or incomplete")
    candidates = table
    if minimum_recall is not None:
        if not 0 < minimum_recall <= 1:
            raise ValueError("minimum_recall must be in (0, 1]")
        candidates = table[table.recall >= minimum_recall]
        if candidates.empty:
            raise ValueError("No threshold satisfies the requested minimum recall")
        ordered = candidates.sort_values(
            ["specificity", "f1", "threshold"],
            ascending=[False, False, False],
        )
        return ordered.iloc[0]
    if metric not in {"f1", "youden_j"}:
        raise ValueError("metric must be 'f1' or 'youden_j'")
    ordered = candidates.sort_values(
        [metric, "recall", "threshold"],
        ascending=[False, False, False],
    )
    return ordered.iloc[0]
