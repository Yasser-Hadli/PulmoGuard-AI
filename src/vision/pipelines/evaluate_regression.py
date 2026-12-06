"""Evaluate the selected surface regressor against U-Net V4 on the test split."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from ..config import VisionPaths
from ..data.dataloaders import make_loader
from ..training.engine import select_device
from .train_regression import build_regressor, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    version = parser.parse_args().version
    checkpoint = Path("models/regression") / version / "resnet18_best.pt"
    paths = VisionPaths.from_env()
    paths.require_inputs()
    output = paths.artifacts_dir / "regression" / version / "test"
    selected = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validation = json.loads((output.parent / "validation.json").read_text())
    if validation["split"] != "val" or validation["epoch"] != selected["epoch"]:
        raise ValueError("The checkpoint does not match the completed validation run")
    unet_root = paths.artifacts_dir / "segmentation/v4/test"
    unet_result = json.loads((unet_root / "metrics.json").read_text())
    if unet_result["split"] != "test":
        raise ValueError("U-Net predictions must use the test split")
    unet = pd.read_csv(unet_root / "per_image.csv", usecols=["image_id", "predicted_area_pct"])
    unet = unet.rename(columns={"predicted_area_pct": "unet_area_pct"})
    device = select_device()
    model = build_regressor(selected)
    loader = make_loader("test", "regression", paths=paths, size=selected["image_size"],
                         batch_size=selected["config"]["batch_size"], augment=False)
    print(f"Régression · époque {selected['epoch']} · test · {device.type}", flush=True)
    metrics, frame = validate(model.to(device), loader, device, selected["small_cutoff_pct"])
    if set(unet.image_id) != set(frame.image_id):
        raise ValueError("The two methods did not evaluate the same test radiographs")
    frame = frame.merge(unet, on="image_id", validate="one_to_one")
    frame["unet_error_pp"] = frame.unet_area_pct - frame.target_pct
    positive = frame.target_pct > 0
    small = positive & (frame.target_pct <= selected["small_cutoff_pct"])
    groups = {}
    for name, subset in (("positive", positive), ("negative", ~positive), ("small", small)):
        groups[name] = {
            "images": int(subset.sum()),
            "regression_mae_pp": float(frame.loc[subset, "error_pp"].abs().mean()),
            "unet_mae_pp": float(frame.loc[subset, "unet_error_pp"].abs().mean()),
        }
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "per_image.csv", index=False)
    result = {
        "split": "test", "checkpoint": str(checkpoint), "epoch": selected["epoch"],
        "small_cutoff_pct": selected["small_cutoff_pct"], "unet_checkpoint": unet_result["checkpoint"],
        "unet_threshold": unet_result["threshold"],
        "unet_min_component_pixels": unet_result["min_component_pixels"],
        "metrics": metrics, "groups": groups,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Estimation de surface sur le test interne", "",
        f"Régresseur {version.upper()}, époque {selected['epoch']}. U-Net V4 au seuil {unet_result['threshold']:.2f} "
        f"avec un filtre de {unet_result['min_component_pixels']} pixels.",
        "Les deux méthodes sont comparées au même pourcentage annoté par RLE sur la radio d’origine.",
        f"Petits masques : cibles positives ne dépassant pas {selected['small_cutoff_pct']:.4f} %, "
        "limite fixée sur le train.", "",
        "| Radios | Effectif | MAE régresseur (points) | MAE U-Net (points) |",
        "|---|---:|---:|---:|",
    ]
    for name, label in (("positive", "Positives"), ("negative", "Négatives"), ("small", "Petites zones")):
        record = groups[name]
        lines.append(f"| {label} | {record['images']} | {record['regression_mae_pp']:.3f} | "
                     f"{record['unet_mae_pp']:.3f} |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
