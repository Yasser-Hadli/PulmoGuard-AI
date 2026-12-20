"""Evaluate U-Net on the internal test split with the fixed V4 settings."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from ..config import VisionPaths
from ..data.dataloaders import make_loader
from ..models.unet import build_unet
from ..training.engine import select_device
from ..validation.segmentation import filter_small_components, mask_surface_pct, segmentation_scores
from .analyze_segmentation_thresholds import summarize


GRID = 384
THRESHOLD = 0.30
MIN_AREA = 128


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", choices=("v4", "v5", "v6"), default="v4")
    args = parser.parse_args()
    paths = VisionPaths.from_env()
    paths.require_inputs()
    root = paths.artifacts_dir / "segmentation"
    version = args.model
    output = args.output or root / version / "test"
    validation_runs = {"v4": "v1_vs_v4", "v5": "v4_vs_v5", "v6": "v4_v5_v6"}
    validation = root / validation_runs[version]
    checkpoint_path = Path("models/segmentation") / version / "unet_best.pt"
    run = json.loads((validation / "run.json").read_text())
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if run["split"] != "val" or run["grid"] != GRID or run["checkpoints"][version]["sha256"] != checkpoint_sha:
        raise ValueError(f"{version.upper()} checkpoint or evaluation grid does not match the validation run")
    if THRESHOLD not in run["thresholds"] or MIN_AREA not in run["min_component_pixels"]:
        raise ValueError("The locked setting was not in the validation sweep")
    validation_rows = pd.read_csv(validation / "per_image.csv")
    setting = validation_rows[
        (validation_rows.model == version) & (validation_rows.threshold == THRESHOLD)
        & (validation_rows.min_component_pixels == MIN_AREA)
    ]
    small_cutoff = float(setting.loc[setting.target_pixels > 0, "target_pixels"].quantile(1 / 3))
    reference = summarize(setting, small_cutoff=small_cutoff)
    if not np.isfinite(small_cutoff):
        raise ValueError("The locked validation setting has no positive reference masks")

    cv2.setNumThreads(1)
    device = select_device()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = build_unet(config).to(device).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = make_loader("test", "segmentation", paths=paths, size=GRID,
                         batch_size=config["batch_size"], augment=False)
    rows = []
    with torch.inference_mode():
        for index, batch in enumerate(loader, 1):
            images = batch["image"].to(device)
            size = config["image_size"]
            scores = segmentation_scores(model, images, size, GRID)
            for image_id, pred, label, shape in zip(
                batch["ImageId"], scores.cpu().numpy()[:, 0] >= THRESHOLD,
                batch["target"].numpy()[:, 0] >= .5, batch["original_shape"].tolist(),
            ):
                mask = filter_small_components(pred, MIN_AREA)
                hit = int(np.count_nonzero(mask & label))
                target, count = int(label.sum()), int(mask.sum())
                predicted_pct = mask_surface_pct(mask, shape)
                target_pct = mask_surface_pct(label, shape)
                rows.append({
                    "image_id": image_id, "target_pixels": target, "predicted_pixels": count,
                    "intersection": hit, "dice": 2 * hit / (target + count) if target + count else 1,
                    "iou": hit / (target + count - hit) if target + count else 1,
                    "predicted_area_pct": predicted_pct, "target_area_pct": target_pct,
                    "area_error_pp": predicted_pct - target_pct,
                })
            if index % 25 == 0 or index == len(loader):
                print(f"Test {version.upper()} · {index}/{len(loader)} lots", flush=True)

    frame = pd.DataFrame(rows)
    expected = pd.read_csv(paths.splits_dir / "test.csv").set_index("ImageId").positive.astype(bool)
    observed = frame.set_index("image_id").target_pixels.gt(0)
    if not observed.index.is_unique or not expected.sort_index().equals(observed.sort_index()):
        raise ValueError("The evaluation did not reproduce the test split IDs and labels")
    positive = frame[frame.target_pixels > 0]
    small = positive[positive.target_pixels <= small_cutoff]
    results = summarize(frame, small_cutoff=small_cutoff)
    results.update(
        split="test", epoch=checkpoint["epoch"], checkpoint=str(checkpoint_path), checkpoint_sha256=checkpoint_sha,
        grid=GRID, threshold=THRESHOLD, min_component_pixels=MIN_AREA, connectivity=8,
        small_cutoff_pixels=small_cutoff, device=device.type,
        split_sha256=hashlib.sha256((paths.splits_dir / "test.csv").read_bytes()).hexdigest(),
        area_mae_pp=float(frame.area_error_pp.abs().mean()),
        area_mae_positive_pp=float(positive.area_error_pp.abs().mean()),
        area_mae_small_pp=float(small.area_error_pp.abs().mean()),
        area_bias_positive_pp=float(positive.area_error_pp.mean()),
    )
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "per_image.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    lines = [
        f"# Évaluation U-Net {version.upper()} sur le test interne", "",
        f"Checkpoint époque {checkpoint['epoch']}, seuil {THRESHOLD:.2f}, composantes de {MIN_AREA} pixels minimum sur une grille {GRID} × {GRID}.",
        f"Le groupe des petits masques utilise la limite fixée en validation ({small_cutoff:.0f} pixels).",
        "", "| Mesure | Validation au même réglage | Test |", "|---|---:|---:|",
    ]
    for label, key, fmt in (
        ("Dice positif", "dice_positive", ".3f"), ("IoU positif", "iou_positive", ".3f"),
        ("Dice petits masques", "dice_small", ".3f"), ("Nombre de petits masques", "small_positive_images", "d"),
        ("Positifs avec masque vide", "empty_positive", "d"),
        ("Négatifs coloriés", "false_positive_masks", "d"),
        ("Part des négatifs coloriés", "false_positive_rate", ".1%"),
    ):
        lines.append(f"| {label} | {reference[key]:{fmt}} | {results[key]:{fmt}} |")
    lines += [
        "", f"Erreur absolue moyenne de surface sur les positifs : {results['area_mae_positive_pp']:.2f} points de pourcentage.",
        f"Sur les petites zones : {results['area_mae_small_pp']:.2f} points.",
        "La surface est exprimée en pourcentage de la projection radiographique. Le calcul exclut le remplissage du redimensionnement.",
        "Ce découpage est interne au corpus SIIM–ACR. Le même lot de radios a déjà servi à l’évaluation de classification.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output / "report.md")


if __name__ == "__main__":
    main()
