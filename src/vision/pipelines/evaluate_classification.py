"""Evaluate a frozen classification checkpoint once on the final test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from ..config import VisionPaths
from ..data.classification import build_classification_loaders, positive_weight_tensor
from ..models import build_classifier
from ..training.configuration import load_classification_config
from ..training.engine import run_epoch, select_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/classification.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--output", default="artifacts/vision/classification/test_metrics.json"
    )
    args = parser.parse_args()
    config = load_classification_config(args.config)
    threshold = args.threshold if args.threshold is not None else float(config.training["decision_threshold"])
    if not 0 < threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    checkpoint_path = args.checkpoint or config.outputs["checkpoint"]
    device = select_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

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
    loaders = build_classification_loaders(
        paths,
        batch_size=int(config.data["batch_size"]),
        image_size=int(config.data["image_size"]),
        num_workers=int(config.data["num_workers"]),
        seed=config.seed,
        augment=False,
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=positive_weight_tensor(loaders.balance, device)
    )
    metrics = run_epoch(
        model,
        loaders.test,
        criterion,
        device,
        threshold=threshold,
        show_progress=True,
        progress_description="Test",
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({**metrics, "threshold": threshold, "checkpoint": checkpoint_path}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
