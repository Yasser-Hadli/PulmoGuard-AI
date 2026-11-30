"""Train the ResNet18 classifier using train and validation splits only."""

from __future__ import annotations

import argparse
import math

import torch
from torch import nn

from ..config import VisionPaths
from ..data.classification import build_classification_loaders, positive_weight_tensor
from ..models import build_classifier
from ..training.configuration import load_classification_config
from ..training.engine import (
    run_epoch,
    save_checkpoint,
    save_history,
    select_device,
    set_reproducible_seed,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/classification.yaml")
    args = parser.parse_args()
    config = load_classification_config(args.config)
    set_reproducible_seed(config.seed)
    paths = VisionPaths.from_env()
    paths.require_inputs()

    print("Chargement des partitions et préparation des DataLoaders...", flush=True)
    loaders = build_classification_loaders(
        paths,
        batch_size=int(config.data["batch_size"]),
        image_size=int(config.data["image_size"]),
        num_workers=int(config.data["num_workers"]),
        seed=config.seed,
        augment=bool(config.data["augment"]),
    )
    print("Initialisation du modèle ResNet18...", flush=True)
    model = build_classifier(
        str(config.model["name"]),
        pretrained=bool(config.model["pretrained"]),
        input_strategy=str(config.model["input_strategy"]),
        dropout=float(config.model["dropout"]),
        freeze_backbone=bool(config.model["freeze_backbone"]),
    )
    device = select_device()
    model.to(device)
    total_epochs = int(config.training["epochs"])
    print(
        f"Prêt : device={device.type} epochs={total_epochs} "
        f"train_batches={len(loaders.train)} "
        f"validation_batches={len(loaders.validation)}",
        flush=True,
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=positive_weight_tensor(loaders.balance, device)
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(config.training["learning_rate"]),
        weight_decay=float(config.training["weight_decay"]),
    )

    monitor = str(config.training["monitor"])
    patience = int(config.training["early_stopping_patience"])
    threshold = float(config.training["decision_threshold"])
    history: list[dict[str, object]] = []
    best_score = -math.inf
    epochs_without_improvement = 0

    for epoch in range(1, total_epochs + 1):
        print(f"\n=== Époque {epoch}/{total_epochs} ===", flush=True)
        train_metrics = run_epoch(
            model,
            loaders.train,
            criterion,
            device,
            threshold=threshold,
            optimizer=optimizer,
            use_amp=bool(config.training["use_amp"]),
            show_progress=True,
            progress_description="Entraînement",
        )
        validation_metrics = run_epoch(
            model,
            loaders.validation,
            criterion,
            device,
            threshold=threshold,
            use_amp=False,
            show_progress=True,
            progress_description="Validation",
        )
        history.append(
            {"epoch": epoch, "train": train_metrics, "validation": validation_metrics}
        )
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
        save_history(history, config.outputs["history"], config.outputs["curves"])
        print(
            f"Résumé époque {epoch}/{total_epochs} : "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={validation_metrics['loss']:.4f} "
            f"val_{monitor}={score:.4f}",
            flush=True,
        )
        if epochs_without_improvement >= patience:
            print(f"Early stopping after {epoch} epochs")
            break


if __name__ == "__main__":
    main()
