"""Train the ResNet18 classifier using train and validation splits only."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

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


class SmoothedBCEWithLogitsLoss(nn.BCEWithLogitsLoss):
    """BCE whose binary targets are pulled toward 0.5: 1 -> 1 - s/2, 0 -> s/2."""

    def __init__(self, smoothing: float, **kwargs) -> None:
        super().__init__(**kwargs)
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return super().forward(logits, targets * (1 - self.smoothing) + 0.5 * self.smoothing)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/classification.yaml")
    parser.add_argument("--resume", type=Path, help="Save and resume training at epoch boundaries")
    args = parser.parse_args()
    config = load_classification_config(args.config)
    resume = None
    if args.resume is not None and args.resume.exists():
        resume = torch.load(args.resume, map_location="cpu", weights_only=True)
        if resume["config"] != config.raw:
            raise ValueError("Resume checkpoint configuration differs from the requested run")
    set_reproducible_seed(config.seed)
    paths = VisionPaths.from_env()
    paths.require_inputs()
    manifest_value = config.data.get("train_manifest")
    train_manifest = paths.dataset_dir / Path(manifest_value).expanduser() if manifest_value else None

    print("Chargement des partitions et préparation des DataLoaders...", flush=True)
    if train_manifest is not None:
        print(f"Train PNG : {train_manifest.resolve()} · augmentation en ligne désactivée", flush=True)
    loaders = build_classification_loaders(
        paths,
        batch_size=int(config.data["batch_size"]),
        image_size=int(config.data["image_size"]),
        num_workers=int(config.data["num_workers"]),
        seed=config.seed,
        augment=bool(config.data["augment"]),
        augmentation=config.data.get("augmentation"),
        train_manifest=train_manifest,
    )
    print("Initialisation du modèle ResNet18...", flush=True)
    model = build_classifier(
        str(config.model["name"]),
        pretrained=resume is None and bool(config.model["pretrained"]),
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
    # Label smoothing only softens the training targets; validation keeps the
    # true labels so its loss stays comparable across versions.
    smoothing = float(config.training.get("label_smoothing", 0.0))
    train_criterion = (
        SmoothedBCEWithLogitsLoss(
            smoothing, pos_weight=positive_weight_tensor(loaders.balance, device)
        )
        if smoothing
        else criterion
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.training["learning_rate"]),
        weight_decay=float(config.training["weight_decay"]),
    )
    scheduler_config = config.training.get("scheduler")
    scheduler = None
    if scheduler_config is not None:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=str(scheduler_config.get("mode", "min")),
            factor=float(scheduler_config["factor"]),
            patience=int(scheduler_config["patience"]),
            min_lr=float(scheduler_config.get("min_lr", 0.0)),
        )

    monitor = str(config.training["monitor"])
    patience = int(config.training["early_stopping_patience"])
    threshold = float(config.training["decision_threshold"])
    freeze_epochs = int(config.training.get("freeze_backbone_epochs", 0))
    fine_tune_learning_rate = float(
        config.training.get("fine_tune_learning_rate", config.training["learning_rate"])
    )
    history: list[dict[str, object]] = []
    best_score = -math.inf
    best_loss = math.inf
    epochs_without_improvement = 0

    if resume is not None:
        model.load_state_dict(resume["model"])
        model.set_backbone_trainable(not resume["backbone_frozen"])
        optimizer.load_state_dict(resume["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(resume["scheduler"])
        history = resume["history"]
        best_score = resume["best_score"]
        best_loss = resume["best_loss"]
        epochs_without_improvement = resume["epochs_without_improvement"]
        loaders.train.generator.set_state(resume["loader_rng"])
        torch.set_rng_state(resume["cpu_rng"])
        if device.type == "mps" and resume.get("mps_rng") is not None:
            torch.mps.set_rng_state(resume["mps_rng"])
        if device.type == "cuda" and resume.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(resume["cuda_rng"])
        print(f"Reprise après l’époque {len(history)}", flush=True)
        del resume

    for epoch in range(len(history) + 1, total_epochs + 1):
        if epochs_without_improvement >= patience:
            break
        if epoch == freeze_epochs + 1 and model.backbone_frozen:
            model.set_backbone_trainable(True)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = fine_tune_learning_rate
            print(
                "Backbone débloqué : début du fine-tuning complet "
                f"avec learning_rate={fine_tune_learning_rate:.2e}",
                flush=True,
            )
        phase = "tête seule" if model.backbone_frozen else "fine-tuning complet"
        current_learning_rate = float(optimizer.param_groups[0]["lr"])
        print(f"\n=== Époque {epoch}/{total_epochs} ===", flush=True)
        print(
            f"Phase : {phase} | learning_rate={current_learning_rate:.2e}",
            flush=True,
        )
        train_metrics = run_epoch(
            model,
            loaders.train,
            train_criterion,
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
            {
                "epoch": epoch,
                "phase": phase,
                "learning_rate": current_learning_rate,
                "train": train_metrics,
                "validation": validation_metrics,
            }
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
        validation_loss = float(validation_metrics["loss"])
        checkpoint_loss = config.outputs.get("checkpoint_loss")
        if checkpoint_loss is not None and validation_loss < best_loss:
            best_loss = validation_loss
            save_checkpoint(
                checkpoint_loss,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                validation_metrics=validation_metrics,
                config=config.raw,
            )
        if scheduler is not None:
            scheduler_monitor = str(scheduler_config.get("monitor", "loss"))
            scheduler.step(float(validation_metrics[scheduler_monitor]))
        next_learning_rate = float(optimizer.param_groups[0]["lr"])
        save_history(history, config.outputs["history"], config.outputs["curves"])
        if args.resume is not None:
            args.resume.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.resume.with_suffix(".tmp")
            torch.save(
                {
                    "config": config.raw,
                    "model": model.state_dict(),
                    "backbone_frozen": model.backbone_frozen,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "history": history,
                    "best_score": best_score,
                    "best_loss": best_loss,
                    "epochs_without_improvement": epochs_without_improvement,
                    "loader_rng": loaders.train.generator.get_state(),
                    "cpu_rng": torch.get_rng_state(),
                    "mps_rng": torch.mps.get_rng_state() if device.type == "mps" else None,
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                },
                temporary,
            )
            temporary.replace(args.resume)
        print(
            f"Résumé époque {epoch}/{total_epochs} : "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={validation_metrics['loss']:.4f} "
            f"val_{monitor}={score:.4f} "
            f"lr={current_learning_rate:.2e}->{next_learning_rate:.2e}",
            flush=True,
        )
        if epochs_without_improvement >= patience:
            print(f"Early stopping after {epoch} epochs")
            break


if __name__ == "__main__":
    main()
