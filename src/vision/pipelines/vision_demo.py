"""Select local validation cases and run the published vision models."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import VisionPaths
from ..data.annotations import merge_masks
from ..data.datasets import load_annotations
from ..data.dicom import index_dicoms, read_dicom, resize
from ..models import build_classifier
from ..models.unet import build_unet
from ..validation.segmentation import filter_small_components, segmentation_scores
from .train_regression import build_regressor


def load_models(classification_path, segmentation_path=None):
    classifier, size = load_classifier(classification_path)
    segmenter, segmentation_size = load_segmenter(segmentation_path) if segmentation_path is not None else (None, None)
    return classifier, size, segmenter, segmentation_size


def load_classifier(classification_path):
    result = torch.load(classification_path, map_location="cpu", weights_only=True)
    config = result["config"]
    classifier = build_classifier(config["model"]["name"], pretrained=False,
                                  input_strategy=config["model"]["input_strategy"],
                                  dropout=config["model"]["dropout"], freeze_backbone=False)
    classifier.load_state_dict(result["model_state_dict"])
    return classifier.eval(), config["data"]["image_size"]


def load_segmenter(segmentation_path):
    result = torch.load(segmentation_path, map_location="cpu", weights_only=True)
    model = build_unet(result["config"])
    model.load_state_dict(result["model_state_dict"])
    return model.eval(), result["config"]["image_size"]


@torch.inference_mode()
def predict(image, models, *, grid_size=None, threshold=0.5, minimum_pixels=0):
    classifier, size, segmenter, segmentation_size = models
    score = predict_classification(image, (classifier, size))
    if segmenter is None:
        return score, None, None
    display = resize(image, grid_size or segmentation_size)
    mask = predict_mask(display, (segmenter, segmentation_size), threshold, minimum_pixels)
    return score, display, mask


@torch.inference_mode()
def predict_classification(image, classifier):
    model, size = classifier
    return model(torch.from_numpy(resize(image, size))[None, None]).sigmoid().item()


@torch.inference_mode()
def predict_mask(display, segmenter, threshold, minimum_pixels):
    model, size = segmenter
    scores = segmentation_scores(model, torch.from_numpy(display)[None, None], size, display.shape[0])
    mask = filter_small_components(scores[0, 0].numpy() >= threshold, minimum_pixels)
    return mask


MASK_STATES = ("ok", "mask_empty", "mask_suppressed")


def apply_classifier_gate(mask, score, gate_threshold=None):
    """Return the displayed mask and its state after the optional classifier gate.

    ``mask_empty``: the U-Net drew nothing. ``mask_suppressed``: the U-Net drew a
    zone but the classifier score is below ``gate_threshold``; the raw mask is
    kept by the caller for transparency. ``ok``: the mask is displayed as is.
    """
    if not mask.any():
        return mask, "mask_empty"
    if gate_threshold is not None and score < gate_threshold:
        return np.zeros_like(mask), "mask_suppressed"
    return mask, "ok"


def load_surface_regressor(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    return build_regressor(checkpoint).eval(), int(checkpoint["image_size"])


@torch.inference_mode()
def predict_surface(image, regressor):
    model, size = regressor
    return model(torch.from_numpy(resize(image, size))[None, None]).clamp(0, 100).item()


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
    release_file = Path(__file__).resolve().parents[3] / "vision" / "demo_release.json"
    if release_file.exists():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        release_config = json.loads(release_file.read_text(encoding="utf-8"))
        segmentation = release_config["segmentation"]
        if args.release:
            release = VisionPaths.from_env().artifacts_dir / "demo" / "release.json"
            release.write_text(json.dumps({
                **release_config, "classification": selection, "examples": examples,
            }, indent=2, ensure_ascii=False))
        models = load_models(selection["checkpoint"], segmentation["checkpoint"])
        gate = segmentation.get("gate")
        gate_classifier = load_classifier(gate["checkpoint"]) if gate else None
        files = index_dicoms(paths.dicom_dir)
        annotations = load_annotations(paths.annotations_csv)
        figure, axes = plt.subplots(2, len(examples), figsize=(12, 6))
        for column, (label, image_id) in enumerate(examples.items()):
            image, shape = read_dicom(files[image_id])
            score, display, mask = predict(
                image, models, grid_size=segmentation["grid_size"],
                threshold=segmentation["threshold"], minimum_pixels=segmentation["minimum_pixels"],
            )
            if gate:
                mask, _ = apply_classifier_gate(mask, predict_classification(image, gate_classifier), gate["threshold"])
            target =resize(merge_masks(annotations[image_id], shape), mask.shape[-1], mask=True).astype(bool)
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
