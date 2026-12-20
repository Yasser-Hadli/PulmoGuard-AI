"""Compare U-Net thresholds and component filters on the validation split."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..config import VisionPaths
from ..data.dataloaders import make_loader
from ..models.unet import build_unet
from ..training.engine import select_device
from .vision_demo import overlay


THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
MIN_AREAS = (0, 16, 64, 128)


def filtered_masks(mask, minimum_areas=MIN_AREAS[1:]):
    yield 0, mask
    if mask.any():
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        areas = stats[:, cv2.CC_STAT_AREA]
        for minimum in minimum_areas:
            keep = areas >= minimum
            keep[0] = False
            yield minimum, keep[labels]
    else:
        for minimum in minimum_areas:
            yield minimum, mask


def summarize(frame, *, small_cutoff=None):
    positive = frame[frame.target_pixels > 0]
    negative = frame[frame.target_pixels == 0]
    cutoff = positive.target_pixels.quantile(1 / 3) if small_cutoff is None else small_cutoff
    small = positive[positive.target_pixels <= cutoff]
    false_zones = negative.predicted_pixels
    colored = int((false_zones > 0).sum())
    return {
        "positive_images": len(positive), "negative_images": len(negative),
        "small_positive_images": len(small),
        "dice_positive": positive.dice.mean(), "iou_positive": positive.iou.mean(),
        "dice_small": small.dice.mean(),
        "empty_positive": int((positive.predicted_pixels == 0).sum()),
        "positive_with_overlap": int((positive.intersection > 0).sum()),
        "false_positive_masks": colored, "false_positive_rate": colored / len(negative),
        "negative_mean_pixels": false_zones.mean(), "negative_p95_pixels": false_zones.quantile(.95),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=("v1", "v2", "v3", "v4", "v5", "v6"), default=("v1", "v2"),
                        help="U-Net checkpoints to compare, including the V1 reference")
    args = parser.parse_args()
    if "v1" not in args.models or len(set(args.models)) != len(args.models):
        parser.error("--models must include v1 and contain no duplicates")
    paths = VisionPaths.from_env()
    for version in args.models:
        checkpoint_path = Path(f"models/segmentation/{version}/unet_best.pt")
        validation_path = paths.artifacts_dir / "segmentation" / version / "validation.json"
        if not checkpoint_path.is_file() or not validation_path.is_file():
            parser.error(f"Entraînement ou validation manquante pour {version.upper()}")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    device = select_device()
    loader = make_loader("val", "segmentation", paths=paths, size=384, batch_size=8, augment=False)
    previous = pd.DataFrame(json.loads(
        (paths.artifacts_dir / "segmentation/v1/validation_images.json").read_text()
    ))
    positives = previous[previous.target > 0]
    negatives = previous[previous.target == 0]
    small = positives[positives.target <= positives.target.quantile(1 / 3)]
    examples = {
        "Petit masque bien recouvert": small.nlargest(1, "dice").iloc[0].image_id,
        "Petit masque mal recouvert": small[small.dice < .1].nlargest(1, "prediction").iloc[0].image_id,
        "Négatif avec petite zone": negatives[negatives.prediction > 0].nsmallest(1, "prediction").iloc[0].image_id,
        "Négatif avec grande zone": negatives.nlargest(1, "prediction").iloc[0].image_id,
    }
    retained = {}
    rows = []
    metadata = {"split": "val", "grid": 384, "device": device.type, "thresholds": THRESHOLDS,
                "min_component_pixels": MIN_AREAS, "connectivity": 8,
                "split_sha256": hashlib.sha256((paths.splits_dir / "val.csv").read_bytes()).hexdigest(),
                "checkpoints": {}, "examples": examples}
    for version in args.models:
        path = Path(f"models/segmentation/{version}/unet_best.pt")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        metadata["checkpoints"][version] = {"path": str(path), "epoch": checkpoint["epoch"],
                                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        model = build_unet(config).to(device).eval()
        model.load_state_dict(checkpoint["model_state_dict"])
        size = config["image_size"]
        with torch.inference_mode():
            for step, batch in enumerate(loader, 1):
                images = batch["image"].to(device)
                model_input = images if size == 384 else F.interpolate(
                    images, (size, size), mode="bilinear", align_corners=False)
                scores = model(model_input).sigmoid()
                if size != 384:
                    scores = F.interpolate(scores, (384, 384), mode="bilinear", align_corners=False)
                for image_id, score, target, image in zip(
                    batch["ImageId"], scores.cpu().numpy()[:, 0],
                    batch["target"].numpy()[:, 0] >= .5, batch["image"].numpy()[:, 0],
                ):
                    if image_id in examples.values():
                        retained[version, image_id] = image.copy(), target.copy(), score.copy()
                    truth = int(target.sum())
                    for threshold in THRESHOLDS:
                        for area, mask in filtered_masks(score >= threshold):
                            count = int(mask.sum())
                            hit = int(np.count_nonzero(mask & target))
                            rows.append({
                                "model": version, "image_id": image_id, "threshold": threshold,
                                "min_component_pixels": area, "target_pixels": truth,
                                "predicted_pixels": count, "intersection": hit,
                                "dice": 2 * hit / (count + truth) if count + truth else 1,
                                "iou": hit / (count + truth - hit) if count + truth else 1,
                            })
                if step % 25 == 0 or step == len(loader):
                    print(f"{version.upper()} · {step}/{len(loader)} lots", flush=True)

    per_image = pd.DataFrame(rows)
    keys = ["model", "threshold", "min_component_pixels"]
    table = pd.DataFrame([{**dict(zip(keys, key)), **summarize(group)}
                          for key, group in per_image.groupby(keys)])
    per_image.to_csv(output / "per_image.csv", index=False)
    table.to_csv(output / "comparison.csv", index=False)
    baseline = table[(table.threshold == .5) & (table.min_component_pixels == 0)]
    for row in baseline.itertuples():
        reference_path = paths.artifacts_dir / "segmentation" / row.model / "validation.json"
        reference = json.loads(reference_path.read_text())
        if abs(row.dice_positive - reference["dice_positive"]) > .001 or abs(
            row.false_positive_masks - reference["false_positive_masks"]
        ) > 2:
            raise ValueError(f"Le contrôle du seuil 0,50 diverge de la référence {row.model}")

    # Match both models against the same minimum overlap on small positive cases.
    small_floor = float(baseline.loc[baseline.model == "v1", "dice_small"].iloc[0])
    candidates = table[table.dice_small >= small_floor]
    compromise = candidates.sort_values(
        ["false_positive_masks", "dice_positive", "negative_mean_pixels"],
        ascending=[True, False, True],
    ).iloc[0]
    peak = table.sort_values(["dice_positive", "false_positive_masks"], ascending=[False, True]).iloc[0]
    metadata["selection"] = {"small_dice_floor": small_floor, "compromise": compromise.to_dict(),
                             "peak_dice": peak.to_dict()}
    (output / "run.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# U-Net · analyse des seuils sur la validation", "",
        "Sept seuils et quatre tailles minimales ont été testés par modèle, sur une grille commune de 384 × 384.",
        "Les composantes utilisent une connectivité à huit voisins. Les références au seuil 0,50 ont été vérifiées.", "",
        "| Réglage | Modèle | Seuil | Min. pixels | Dice positif | Dice petits masques | Négatifs coloriés | Pixels coloriés par négatif (moy.) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    fixed = table[(table.threshold == 0.30) & (table.min_component_pixels == 128)]
    fixed_comparison = [("Réglage V4 commun", row) for row in fixed.itertuples() if row.model in {"v4", "v5", "v6"}]
    for name, row in [("Référence", row) for row in baseline.itertuples()] + fixed_comparison + [
        ("Dice maximal", peak), ("Compromis", compromise),
    ]:
        lines.append(f"| {name} | {row.model.upper()} | {row.threshold:.2f} | {row.min_component_pixels} | "
                     f"{row.dice_positive:.4f} | {row.dice_small:.4f} | {row.false_positive_masks} | {row.negative_mean_pixels:.1f} |")
    lines += ["", f"Pour le compromis, le Dice sur les petits masques doit rester au moins à {small_floor:.4f} "
              "(référence V1). Parmi ces réglages, celui avec le moins de négatifs coloriés est retenu, "
              "puis le Dice positif le plus élevé départage les égalités.", "",
              "Les seuils sont explorés et comparés sur la validation. Ces mesures servent à choisir "
              "les prochains essais. Elles ne constituent pas une mesure indépendante sur le test."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(len(examples), 4, figsize=(10, 10))
    for index, (label, image_id) in enumerate(examples.items()):
        image, target, score = retained[compromise.model, image_id]
        baseline_mask = score >= .5
        optimized = dict(filtered_masks(score >= compromise.threshold))[compromise.min_component_pixels]
        for col, panel in enumerate((image, overlay(image, target, color=(1, .55, .15)),
                                     overlay(image, baseline_mask), overlay(image, optimized))):
            axes[index, col].imshow(panel, cmap="gray", vmin=0, vmax=1)
            axes[index, col].set_xticks([])
            axes[index, col].set_yticks([])
        axes[index, 0].set_ylabel(label, fontsize=8)
    for axis, title in zip(axes[0], ("Radiographie", "Référence RLE", "Seuil 0,50", "Compromis")):
        axis.set_title(title)
    fig.suptitle(f"U-Net {compromise.model.upper()} · seuil {compromise.threshold:.2f} · minimum {compromise.min_component_pixels} px")
    fig.tight_layout()
    fig.savefig(output / "overlays.png", dpi=155)
    plt.close(fig)
    print(output / "report.md", flush=True)


if __name__ == "__main__":
    main()
