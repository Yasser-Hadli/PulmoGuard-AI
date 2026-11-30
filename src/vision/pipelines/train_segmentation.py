"""Train the U-Net segmentation model using train and validation splits only.

The test split is never loaded here: model selection (best checkpoint, early
stopping) relies exclusively on the validation split.
"""

from __future__ import annotations

import argparse
import math

import torch

from ..config import VisionPaths
from ..data.dataloaders import make_loader
from ..models import build_segmenter
from ..training.configuration import load_segmentation_config
from ..training.engine import save_checkpoint, select_device, set_reproducible_seed
from ..training.segmentation import (
    DiceBCELoss,
    run_segmentation_epoch,
    save_segmentation_history,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/segmentation.yaml")
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional limit of batches per epoch for a quick smoke run.",
    )
    args = parser.parse_args()
    config = load_segmentation_config(args.config)
    set_reproducible_seed(config.seed)
    paths = VisionPaths.from_env()
    paths.require_inputs()

    print("Chargement des partitions et préparation des DataLoaders...", flush=True)
    common = {
        "paths": paths,
        "batch_size": int(config.data["batch_size"]),
        "size": int(config.data["image_size"]),
        "num_workers": int(config.data["num_workers"]),
        "seed": config.seed,
    }
    train_loader = make_loader(
        "train", "segmentation", augment=bool(config.data["augment"]), shuffle=True, **common
    )
    validation_loader = make_loader(
        "val", "segmentation", augment=False, shuffle=False, **common
    )

    print("Initialisation du modèle U-Net (encodeur ResNet18)...", flush=True)
    model = build_segmenter(
        str(config.model["name"]),
        pretrained=bool(config.model["pretrained"]),
        input_strategy=str(config.model["input_strategy"]),
    )
    device = select_device()
    model.to(device)
    total_epochs = int(config.training["epochs"])
    print(
        f"Prêt : device={device.type} epochs={total_epochs} "
        f"train_batches={len(train_loader)} validation_batches={len(validation_loader)}",
        flush=True,
    )

    criterion = DiceBCELoss(dice_weight=float(config.training["dice_weight"]))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.training["learning_rate"]),
        weight_decay=float(config.training["weight_decay"]),
    )
    threshold = float(config.training["mask_threshold"])
    monitor = str(config.training["monitor"])
    patience = int(config.training["early_stopping_patience"])
    history: list[dict[str, object]] = []
    best_score = -math.inf
    epochs_without_improvement = 0

    for epoch in range(1, total_epochs + 1):
        print(f"\n=== Époque {epoch}/{total_epochs} ===", flush=True)
        train_metrics = run_segmentation_epoch(
            model,
            train_loader,
            criterion,
            device,
            threshold=threshold,
            optimizer=optimizer,
            use_amp=bool(config.training["use_amp"]),
            show_progress=True,
            progress_description="Entraînement",
            max_batches=args.max_batches,
        )
        validation_metrics = run_segmentation_epoch(
            model,
            validation_loader,
            criterion,
            device,
            threshold=threshold,
            show_progress=True,
            progress_description="Validation",
            max_batches=args.max_batches,
        )
        history.append({"epoch": epoch, "train": train_metrics, "validation": validation_metrics})
        score = float(validation_metrics[monitor])
        if not math.isnan(score) and score > best_score:
            best_score = score
            epochs_without_improvement = 0
            save_checkpoint(
                config.outputs["checkpoint"],
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                validation_metrics=validation_metrics,
                config=config.raw,
            )
        else:
            epochs_without_improvement += 1
        save_segmentation_history(history, config.outputs["history"], config.outputs["curves"])
        print(
            f"Résumé époque {epoch}/{total_epochs} : "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={validation_metrics['loss']:.4f} "
            f"val_dice={validation_metrics['dice']:.4f} "
            f"val_dice_positive={validation_metrics['dice_positive']:.4f} "
            f"val_negative_empty={validation_metrics['negative_empty_rate']:.4f}",
            flush=True,
        )
        if epochs_without_improvement >= patience:
            print(f"Early stopping after {epoch} epochs")
            break


if __name__ == "__main__":
    main()
