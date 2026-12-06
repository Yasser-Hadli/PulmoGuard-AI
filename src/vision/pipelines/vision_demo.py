"""Select local validation cases and run the published vision models."""

from __future__ import annotations

import json
import argparse

import numpy as np
import pandas as pd
import torch

from ..config import VisionPaths
from ..data.annotations import merge_masks
from ..data.datasets import load_annotations
from ..data.dicom import index_dicoms, read_dicom, resize
from ..models import build_classifier
from ..models.unet import build_unet


def load_models(classification_path, segmentation_path=None):
    result = torch.load(classification_path, map_location="cpu", weights_only=True)
    config = result["config"]
    classifier = build_classifier(config["model"]["name"], pretrained=False,
                                  input_strategy=config["model"]["input_strategy"],
                                  dropout=config["model"]["dropout"], freeze_backbone=False)
    classifier.load_state_dict(result["model_state_dict"])
    segmenter = size = None
    if segmentation_path is not None:
        result = torch.load(segmentation_path, map_location="cpu", weights_only=True)
        size = result["config"]["image_size"]
        segmenter = build_unet(result["config"])
        segmenter.load_state_dict(result["model_state_dict"])
        segmenter.eval()
    return classifier.eval(), config["data"]["image_size"], segmenter, size


@torch.inference_mode()
def predict(image, models):
    classifier, size, segmenter, segmentation_size = models
    score = classifier(torch.from_numpy(resize(image, size))[None, None]).sigmoid().item()
    if segmenter is None:
        return score, None, None
    display = resize(image, segmentation_size)
    mask = segmenter(torch.from_numpy(display)[None, None]).sigmoid()[0, 0].numpy() >= 0.5
    return score, display, mask


def demo_examples(paths: VisionPaths, selection):
    root = paths.artifacts_dir / "classification"
    directory = root if selection["model"] == "V1" else root / selection["model"].lower()
    rows = pd.read_csv(directory / "threshold_analysis" / "validation_predictions.csv")
    hits = rows[(rows.label == 1) & (rows.probability >= selection["threshold"])].copy()
    misses = rows[(rows.label == 1) & (rows.probability < selection["threshold"])]
    negatives = rows[(rows.label == 0) & (rows.probability < selection["threshold"])]
    annotations = load_annotations(paths.annotations_csv)
    hits["area"] = [merge_masks(annotations[i], (1024, 1024)).sum() for i in hits.ImageId]
    examples = {
        "Négatif bien classé": negatives.sort_values("probability").iloc[0].ImageId,
        "Positif bien classé": hits.sort_values("probability").iloc[-1].ImageId,
        "Petite zone détectée": hits.sort_values("area").iloc[0].ImageId,
        "Cas positif raté": misses.sort_values("probability").iloc[-1].ImageId,
    }
    return examples


def overlay(image, mask, color=(0.1, 0.75, 0.45)):
    rgb = np.repeat(image[:, :, None], 3, axis=2)
    rgb[mask] = 0.55 * rgb[mask] + 0.45 * np.asarray(color)
    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true", help="Export the selection and demo identifiers")
    args = parser.parse_args()
    paths = VisionPaths.from_env()
    selection = json.loads((paths.artifacts_dir / "classification" / "v3_selection.json").read_text())
    directory = paths.artifacts_dir / "demo"
    directory.mkdir(exist_ok=True, parents=True)
    examples = demo_examples(paths, selection)
    (directory / "examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False))
    segments = paths.artifacts_dir / "segmentation" / "comparison.json"
    if segments.exists():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        winner = json.loads(segments.read_text())["winner"]
        if args.release:
            release = VisionPaths.from_env().artifacts_dir / "demo" / "release.json"
            release.write_text(json.dumps({
                "classification": selection, "segmentation": winner, "examples": examples,
            }, indent=2, ensure_ascii=False))
        models = load_models(selection["checkpoint"], f"models/segmentation/{winner}/unet_best.pt")
        files = index_dicoms(paths.dicom_dir)
        annotations = load_annotations(paths.annotations_csv)
        figure, axes = plt.subplots(2, len(examples), figsize=(12, 6))
        for column, (label, image_id) in enumerate(examples.items()):
            image, shape = read_dicom(files[image_id])
            score, display, mask = predict(image, models)
            target = resize(merge_masks(annotations[image_id], shape), mask.shape[-1], mask=True).astype(bool)
            axes[0, column].imshow(overlay(display, target, color=(1, .55, .15)))
            axes[0, column].set_title(label, fontsize=9)
            axes[1, column].imshow(overlay(display, mask))
            axes[1, column].set_title(f"Prédiction · score {score:.3f}", fontsize=9)
        for axis in axes.flat:
            axis.axis("off")
        figure.tight_layout()
        figure.savefig(directory / "overlay_examples.png", dpi=150)
        plt.close(figure)


if __name__ == "__main__":
    main()
