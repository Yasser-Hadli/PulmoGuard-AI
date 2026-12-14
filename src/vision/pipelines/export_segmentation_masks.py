"""Export predicted segmentation masks for visual inspection.

By default it uses the validation split, never the final test split, so the
inspection cannot influence model selection on test data. For each selected
image it saves:

* ``<ImageId>_mask.png``     the predicted binary mask (white = pneumothorax);
* ``<ImageId>_overlay.png``  radiograph | ground-truth mask | predicted mask;

and a ``predictions.csv`` summary with Dice and both surface percentages.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from ..config import VisionPaths
from ..data.dataloaders import PulmoDataset
from ..models import build_segmenter
from ..training.configuration import load_segmentation_config
from ..training.engine import select_device
from ..training.segmentation import SegmentationMeter, surface_percent


def select_indices(labels: list[bool], positives: int, negatives: int) -> list[int]:
    """Pick the first N positive and N negative images in split order."""
    positive_indices = [index for index, value in enumerate(labels) if value][:positives]
    negative_indices = [index for index, value in enumerate(labels) if not value][:negatives]
    return positive_indices + negative_indices


def save_overlay(
    path: Path, image: np.ndarray, truth: np.ndarray, prediction: np.ndarray, title: str
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Radiographie")
    for axis, mask, label, color in (
        (axes[1], truth, "Masque de référence", "Greens"),
        (axes[2], prediction, "Masque prédit", "Reds"),
    ):
        axis.imshow(image, cmap="gray")
        axis.imshow(np.ma.masked_where(mask == 0, mask), cmap=color, alpha=0.55, vmin=0, vmax=1)
        axis.set_title(label)
    for axis in axes:
        axis.axis("off")
    figure.suptitle(title, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/segmentation.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--positives", type=int, default=16)
    parser.add_argument("--negatives", type=int, default=8)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    config = load_segmentation_config(args.config)
    checkpoint_path = args.checkpoint or config.outputs["checkpoint"]
    output = Path(args.output or config.outputs["predictions"])
    output.mkdir(parents=True, exist_ok=True)
    threshold = float(config.training["mask_threshold"])

    device = select_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_segmenter(
        str(config.model["name"]),
        pretrained=False,
        input_strategy=str(config.model["input_strategy"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    dataset = PulmoDataset(
        args.split,
        "segmentation",
        paths=VisionPaths.from_env(),
        size=int(config.data["image_size"]),
    )
    labels = (dataset.base.rows.positive == "True").tolist()
    indices = select_indices(labels, args.positives, args.negatives)
    print(f"Export de {len(indices)} prédictions ({args.split}) vers {output}", flush=True)

    rows: list[dict[str, object]] = []
    with torch.no_grad():
        for count, index in enumerate(indices, start=1):
            sample = dataset[index]
            image = sample["image"].unsqueeze(0).to(device)
            target = sample["target"].unsqueeze(0).to(device)
            logits = model(image)
            meter = SegmentationMeter(threshold)
            meter.update(logits, target)
            dice = meter.dice[0]
            probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
            prediction = (probability >= threshold).astype(np.uint8)
            truth = sample["target"][0].numpy().astype(np.uint8)
            image_id = str(sample["ImageId"])
            true_pct = surface_percent(truth)
            predicted_pct = surface_percent(prediction)

            Image.fromarray(prediction * 255).save(output / f"{image_id}_mask.png")
            save_overlay(
                output / f"{image_id}_overlay.png",
                sample["image"][0].numpy(),
                truth,
                prediction,
                f"{image_id} | Dice={dice:.3f} | surface réf.={true_pct:.2f}% "
                f"prédite={predicted_pct:.2f}% (surface 2D, pas une gravité)",
            )
            rows.append(
                {
                    "ImageId": image_id,
                    "positive": labels[index],
                    "dice": round(dice, 4),
                    "true_surface_pct": round(true_pct, 4),
                    "predicted_surface_pct": round(predicted_pct, 4),
                    "max_probability": round(float(probability.max()), 4),
                }
            )
            print(f"[{count}/{len(indices)}] {image_id} dice={dice:.3f}", flush=True)

    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["ImageId"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Résumé enregistré dans {output / 'predictions.csv'}")


if __name__ == "__main__":
    main()
