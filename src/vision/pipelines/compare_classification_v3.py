"""Compare classifier checkpoints on aligned validation predictions."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from ..config import VisionPaths
from ..data.annotations import merge_masks
from ..data.datasets import load_annotations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    variants = parser.add_mutually_exclusive_group()
    for version in ("v4", "v5"):
        variants.add_argument(f"--v3b-{version}", dest="against", action="store_const", const=version,
                              help=f"Compare V3B and {version.upper()} without updating the release selection")
    args = parser.parse_args()
    paths = VisionPaths.from_env()
    root = paths.artifacts_dir / "classification"
    validation = pd.read_csv(paths.splits_dir / "val.csv").set_index("ImageId")
    labels = validation.positive.astype(int).to_numpy()
    positive = labels == 1
    negatives = int((~positive).sum())
    positives = int(positive.sum())
    annotations = load_annotations(paths.annotations_csv)
    areas = np.array([
        int(merge_masks(annotations[image_id], (1024, 1024)).sum())
        for image_id in validation.index[positive]
    ])
    small = areas <= np.quantile(areas, 1 / 3)
    rows = []
    budget_rows = []
    recall_rows = []
    ranking = {}
    selections = {}
    versions = (("V1", root), ("V2", root / "v2"), ("V3A", root / "v3a"), ("V3B", root / "v3b"))
    if args.against:
        baseline = json.loads((root / "v3b" / "threshold_analysis" / "selected_threshold.json").read_text())
        budget = int(baseline["selected"]["false_positive"])
        versions = (("V3B", root / "v3b"), (args.against.upper(), root / args.against))
    for name, directory in versions:
        analysis = directory / "threshold_analysis"
        frame = pd.read_csv(analysis / "validation_predictions.csv").set_index("ImageId")
        if not frame.index.is_unique or set(frame.index) != set(validation.index):
            raise ValueError(f"Validation IDs do not match for {name}")
        frame = frame.reindex(validation.index)
        scores = frame.probability.to_numpy()
        if not np.array_equal(frame.label, labels) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid validation labels or scores for {name}")
        report = json.loads((analysis / "selected_threshold.json").read_text())
        history = json.loads((directory / "history.json").read_text())
        epoch = report["checkpoint_epoch"]
        loss = next(item["validation"]["loss"] for item in history if item["epoch"] == epoch)
        metrics = pd.read_csv(analysis / "threshold_metrics.csv")
        grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
        f1 = metrics.loc[metrics.threshold.isin(grid), "f1"].max()
        auc = roc_auc_score(labels, scores)
        ap = average_precision_score(labels, scores)
        fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
        fp = np.rint(fpr * negatives).astype(int)
        tp = np.rint(tpr * positives).astype(int)
        if name == "V1":
            budget = int((scores[~positive] >= 0.46).sum())
        at_budget = max(np.flatnonzero(fp <= budget), key=lambda i: (tp[i], -fp[i]))
        at_recall = min(np.flatnonzero(tpr >= 0.8), key=lambda i: (fp[i], -tp[i]))
        small_hits = int((scores[positive][small] >= thresholds[at_budget]).sum())
        rows.append(f"| {name} | {epoch} | {auc:.4f} | {ap:.4f} | {loss:.4f} | {f1:.4f} |")
        budget_rows.append(
            f"| {name} | {thresholds[at_budget]:.8g} | {tp[at_budget]} | "
            f"{positives - tp[at_budget]} | {fp[at_budget]} | {tpr[at_budget]:.2%} | "
            f"{small_hits}/{int(small.sum())} |"
        )
        recall_rows.append(
            f"| {name} | {thresholds[at_recall]:.8g} | {tpr[at_recall]:.2%} | "
            f"{fp[at_recall]} | {1 - fpr[at_recall]:.2%} | "
            f"{tp[at_recall] / (tp[at_recall] + fp[at_recall]):.2%} |"
        )
        ranking[name] = (int(tp[at_budget]), -int(fp[at_budget]), ap)
        selections[name] = {
            "threshold": float(thresholds[at_budget]),
            "checkpoint": report["checkpoint"],
        }

    winner = max(ranking, key=ranking.__getitem__)
    if not args.against:
        (root / "v3_selection.json").write_text(
            json.dumps({"model": winner, **selections[winner]}, indent=2),
            encoding="utf-8",
        )
    text = "\n".join([
        "# Comparaison des classifieurs sur la validation",
        "",
        f"Les {len(versions)} modèles ont été comparés sur les mêmes {positives + negatives} images "
        f"({positives} positives et {negatives} négatives).",
        "",
        "| Modèle | Époque | ROC-AUC | Average precision | Val loss | Meilleur F1 sur la grille |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        f"## Au maximum {budget} fausses alertes",
        "",
        "| Modèle | Seuil | Vrais positifs | Faux négatifs | Faux positifs | Recall | Petits masques détectés |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *budget_rows,
        "",
        f"**{winner} arrive en tête en validation** selon le nombre de cas détectés, "
        "puis le plus faible nombre de fausses alertes, puis l’average precision.",
        "Les petits masques correspondent au tiers inférieur des surfaces annotées.",
        "",
        "## Recall d’au moins 80 %",
        "",
        "| Modèle | Seuil | Recall | Faux positifs | Spécificité | Précision |",
        "|---|---:|---:|---:|---:|---:|",
        *recall_rows,
        "",
    ])
    destination = root / (f"v3b_vs_{args.against}.md" if args.against else "v3_comparison.md")
    destination.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
