"""Compare both area regressors and U-Net using the same radiographs."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import VisionPaths


def paired_frame(first, second):
    left = first.set_index("image_id", verify_integrity=True)
    right = second.set_index("image_id", verify_integrity=True)
    if set(left.index) != set(right.index):
        raise ValueError("Predictions do not cover the same radiographs")
    return left.join(right, validate="one_to_one")


def summarize(frame, cutoff):
    positive = frame.target_pct > 0
    results = {}
    for group, subset in (
        ("Positives", positive), ("Petites zones", positive & (frame.target_pct <= cutoff)),
        ("Négatives", ~positive),
    ):
        target = frame.loc[subset, "target_pct"]
        scores = frame.loc[subset, ["v1", "v2", "unet"]].subtract(target, axis=0)
        results[group] = {
            "count": len(target), "mae": scores.abs().mean().to_dict(),
            "bias": scores.mean().to_dict(),
            "zero_predictions": {name: int((frame.loc[subset, name] == 0).sum()) for name in scores},
        }
    results["balanced_mae"] = {
        model: (results["Positives"]["mae"][model] + results["Négatives"]["mae"][model]) / 2
        for model in ("v1", "v2", "unet")
    }
    return results


def main():
    paths = VisionPaths.from_env()
    root = paths.artifacts_dir / "regression"
    validation = {version: json.loads((root / version / "validation.json").read_text())
                  for version in ("v1", "v2")}
    cutoff = validation["v1"]["small_cutoff_pct"]
    if cutoff != validation["v2"]["small_cutoff_pct"]:
        raise ValueError("Small-mask cutoffs differ")
    results = {}
    lines = ["# Régression de surface · V1, V2 et U-Net V4", "",
             "Les erreurs sont en points de pourcentage de la radio originale. "
             f"Les petites zones ont une surface annotée supérieure à zéro et inférieure ou égale à {cutoff:.4f} %.", "",
             f"Checkpoints de validation : V1 époque {validation['v1']['epoch']}, "
             f"V2 époque {validation['v2']['epoch']}. V2 reprend V1 et dégèle layer4.", ""]
    for split in ("val", "test"):
        is_validation = split == "val"
        label = "Validation" if is_validation else "Test interne"
        paths_by_version = {
            version: root / version / ("validation_predictions.csv" if is_validation else "test/per_image.csv")
            for version in ("v1", "v2")
        }
        first, second = [pd.read_csv(paths_by_version[v], usecols=["image_id", "target_pct", "prediction_pct"])
                         for v in ("v1", "v2")]
        merged = paired_frame(first.rename(columns={"prediction_pct": "v1"}),
                              second.rename(columns={"prediction_pct": "v2", "target_pct": "target_check"}))
        if not np.allclose(merged.target_pct, merged.target_check, atol=1e-6, rtol=0):
            raise ValueError(f"Different RLE targets on {split}")
        if is_validation:
            masks = pd.read_csv(paths.artifacts_dir / "segmentation/v1_vs_v4/per_image.csv",
                                usecols=["model", "threshold", "min_component_pixels", "image_id", "predicted_pixels"])
            masks = masks[(masks.model == "v4") & (masks.threshold == .30) & (masks.min_component_pixels == 128)].copy()
            targets = pd.read_csv(paths.artifacts_dir / "targets/regression_targets_val.csv",
                                  usecols=["ImageId", "total_pixels"])
            if not targets.total_pixels.eq(1024 ** 2).all():
                raise ValueError("Validation U-Net surface expects the square SIIM–ACR radiographs")
            masks["unet"] = 100 * masks.predicted_pixels / (384 ** 2)
        else:
            masks = pd.read_csv(paths.artifacts_dir / "segmentation/v4/test/per_image.csv",
                                usecols=["image_id", "predicted_area_pct"])
            masks = masks.rename(columns={"predicted_area_pct": "unet"})
        merged = paired_frame(merged.reset_index(), masks[["image_id", "unet"]])
        stats = summarize(merged, cutoff)
        results[split] = stats
        lines += [f"## {label}", "", "| Radios | Effectif | MAE V1 | MAE V2 | MAE U-Net V4 |",
                  "|---|---:|---:|---:|---:|"]
        for group in ("Positives", "Petites zones", "Négatives"):
            value = stats[group]
            mae = value["mae"]
            lines.append(f"| {group} | {value['count']} | {mae['v1']:.3f} | {mae['v2']:.3f} | {mae['unet']:.3f} |")
        balanced = stats["balanced_mae"]
        bias = stats["Positives"]["bias"]
        lines += ["", f"MAE équilibrée positives/négatives : {balanced['v1']:.3f} en V1 "
                  f"et {balanced['v2']:.3f} en V2.",
                  f"Biais sur les positives (prédiction moins annotation) : {bias['v1']:+.3f} en V1 "
                  f"et {bias['v2']:+.3f} en V2.", ""]
    winner = min(("v1", "v2"), key=results["val"]["balanced_mae"].__getitem__)
    results["preferred_by_validation_balanced_mae"] = winner
    lines += [f"**{winner.upper()} obtient la MAE équilibrée la plus faible sur la validation.** "
              "Les résultats de test sont présentés séparément avec les checkpoints déjà fixés.", ""]
    report = root / "comparison_v1_v2.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    (root / "comparison_v1_v2.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for version in ("v1", "v2"):
        history = pd.DataFrame(json.loads((root / version / "history.json").read_text()))
        axes[0].plot(history.epoch, history.balanced_mae_pp, marker="o", label=version.upper())
    axes[0].set(title="Sélection sur la validation", xlabel="Époque", ylabel="MAE équilibrée (points)")
    axes[0].legend()
    groups = ("Positives", "Petites zones", "Négatives")
    ticks = np.arange(len(groups))
    for index, model in enumerate(("v1", "v2", "unet")):
        axes[1].bar(ticks + (index - 1) * .24, [results["test"][g]["mae"][model] for g in groups],
                    width=.24, label="U-Net V4" if model == "unet" else model.upper())
    axes[1].set(title="Erreur de surface sur le test", ylabel="MAE (points)")
    axes[1].set_xticks(ticks, groups)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(root / "comparison_v1_v2.png", dpi=160)
    plt.close(figure)
    print(report, flush=True)


if __name__ == "__main__":
    main()
