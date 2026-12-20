"""Train, resume, and evaluate a U-Net on a fixed validation grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ..config import VisionPaths
from ..data.dataloaders import make_loader
from ..models.unet import build_unet
from ..training.engine import select_device, set_reproducible_seed


DICE_ON = ("all", "positives")


def segmentation_loss(logits, masks, *, tversky_alpha=None, dice_on="all"):
    """BCE on every pixel plus a per-image Dice (or Tversky) term.

    ``dice_on="all"`` averages the overlap term over every image (original
    behaviour). ``dice_on="positives"`` averages it over images with a reference
    mask only: an empty prediction on a healthy radiograph is then handled by
    BCE alone and can no longer reward predicting nothing everywhere.
    """
    if dice_on not in DICE_ON:
        raise ValueError(f"dice_on must be one of {DICE_ON}")
    probabilities = logits.sigmoid().flatten(1)
    labels = masks.flatten(1)
    true_positive = (probabilities * labels).sum(1)
    if tversky_alpha is None:
        overlap = 2 * true_positive + 1
        volume = probabilities.sum(1) + labels.sum(1) + 1
    else:
        false_positive = (probabilities * (1 - labels)).sum(1)
        false_negative = ((1 - probabilities) * labels).sum(1)
        # Smoothing 0.5 recovers the baseline Dice when alpha is 0.5.
        overlap = true_positive + 0.5
        volume = overlap + tversky_alpha * false_positive + (1 - tversky_alpha) * false_negative
    scores = overlap / volume
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    if dice_on == "positives":
        positive = labels.sum(1) > 0
        if not positive.any():
            return bce
        scores = scores[positive]
    return bce + 1 - scores.mean()


def validate(model, loader, device, size, threshold=0.5, *, tversky_alpha=None, dice_on="all"):
    rows = []
    loss_total, loss_count = 0.0, 0
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            if images.shape[-1] != size:
                images = F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)
            logits = model(images)
            scores = logits.sigmoid()
            if scores.shape[-2:] != batch["target"].shape[-2:]:
                scores = F.interpolate(scores, size=batch["target"].shape[-2:], mode="bilinear", align_corners=False)
                logits = F.interpolate(logits, size=batch["target"].shape[-2:], mode="bilinear", align_corners=False)
            # Same loss as training, on the validation grid; logged only, never used for selection.
            loss = segmentation_loss(logits, batch["target"].to(device), tversky_alpha=tversky_alpha,
                                     dice_on=dice_on)
            loss_total += float(loss) * len(images)
            loss_count += len(images)
            predicted = (scores >= threshold).cpu()
            target = batch["target"] >= 0.5
            intersection = (predicted & target).flatten(1).sum(1)
            for image_id, hit, truth, mask in zip(
                batch["ImageId"], intersection.tolist(),
                target.flatten(1).sum(1).tolist(), predicted.flatten(1).sum(1).tolist(),
            ):
                rows.append({"image_id": image_id, "target": truth, "prediction": mask,
                             "dice": 2 * hit / (truth + mask) if truth + mask else 1.0,
                             "iou": hit / (truth + mask - hit) if truth + mask else 1.0})
    positives = [row for row in rows if row["target"]]
    negatives = [row for row in rows if not row["target"]]
    cutoff = np.quantile([row["target"] for row in positives], 1 / 3)
    small = [row for row in positives if row["target"] <= cutoff]
    report = {
        "positive_images": len(positives),
        "negative_images": len(negatives),
        "small_positive_images": len(small),
        "dice_positive": float(np.mean([row["dice"] for row in positives])),
        "iou_positive": float(np.mean([row["iou"] for row in positives])),
        "dice_small": float(np.mean([row["dice"] for row in small])),
        "missed_positive_masks": sum(row["prediction"] == 0 for row in positives),
        "false_positive_masks": sum(row["prediction"] > 0 for row in negatives),
        "threshold": threshold,
        "val_loss": loss_total / loss_count,
    }
    return report, rows


def atomic_save(value, path):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    alpha = config.get("tversky_alpha")
    if alpha is not None and not (isinstance(alpha, (int, float)) and 0 < alpha < 1):
        parser.error("tversky_alpha must be a number strictly between 0 and 1")
    dice_on = config.get("dice_on", "all")
    if dice_on not in DICE_ON:
        parser.error(f"dice_on must be one of {DICE_ON}")
    # Validations per epoch; patience counts validations. 1 keeps the original schedule.
    evals_per_epoch = config.get("evals_per_epoch", 1)
    if not isinstance(evals_per_epoch, int) or evals_per_epoch < 1:
        parser.error("evals_per_epoch must be a positive integer")
    paths = VisionPaths.from_env()
    paths.require_inputs()
    manifest_value = config.get("train_manifest")
    train_manifest = paths.dataset_dir / Path(manifest_value).expanduser() if manifest_value else None
    output = paths.artifacts_dir / "segmentation" / config["output_name"]
    checkpoint = Path("models/segmentation") / config["output_name"] / "unet_best.pt"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    state_path = output / "training_state.pt"
    device = select_device()
    loss_name = "BCE + Dice" if alpha is None else f"BCE + Tversky (FP={alpha:.2f}, FN={1-alpha:.2f})"
    if dice_on == "positives":
        loss_name += " (recouvrement sur les radios positives)"
    print(f"{config['output_name'].upper()} · {device.type} · {loss_name}", flush=True)
    set_reproducible_seed(config["seed"])
    model = build_unet(config, initialize=not state_path.exists()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    loader_options = {"paths": paths, "batch_size": config["batch_size"], "seed": config["seed"],
                      "num_workers": int(config.get("num_workers", 0))}
    training = make_loader(
        "train", "segmentation", size=config["image_size"], augment=train_manifest is None,
        train_manifest=train_manifest, **loader_options,
    )
    validation = make_loader("val", "segmentation", size=config["evaluation_size"], augment=False, **loader_options)
    if train_manifest is not None:
        print(f"Train PNG : {len(training.dataset)} radios · {len(training)} lots · augmentation en ligne désactivée",
              flush=True)
    history = []
    best, stale, epochs_done = -1.0, 0, 0
    if state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("The existing segmentation run uses another configuration.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        best, stale, history = saved["best"], saved["stale"], saved["history"]
        # Older states hold one history row per epoch.
        epochs_done = saved.get("epochs_done", len(history))
        training.generator.set_state(saved["loader_rng"])
        torch.set_rng_state(saved["torch_rng"])
    loss_options = {"tversky_alpha": alpha, "dice_on": dice_on}
    for epoch in range(epochs_done + 1, config["epochs"] + 1):
        if stale >= config["patience"]:
            break
        model.train()
        total, count = 0.0, 0
        checkpoints = {round(k * len(training) / evals_per_epoch) for k in range(1, evals_per_epoch + 1)}
        for index, batch in enumerate(training, 1):
            images, masks = batch["image"].to(device), batch["target"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(images), masks, **loss_options)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(images)
            count += len(images)
            if index % 50 == 0 or index == len(training):
                print(f"Époque {epoch} · entraînement {index}/{len(training)} · loss {total / count:.4f}", flush=True)
            if index not in checkpoints:
                continue
            # Fractional epoch for a mid-epoch validation, e.g. 2.5.
            position = epoch if index == len(training) else round(epoch - 1 + index / len(training), 2)
            metrics, _ = validate(model, validation, device, config["image_size"], **loss_options)
            result = {"epoch": position, "train_loss": total / count, **metrics}
            history.append(result)
            if metrics["dice_positive"] > best:
                best, stale = metrics["dice_positive"], 0
                atomic_save({"model_state_dict": model.state_dict(), "config": config,
                             "epoch": position, "validation": metrics}, checkpoint)
            else:
                stale += 1
            print(json.dumps(result, ensure_ascii=False), flush=True)
            model.train()
        atomic_save({
            "config": config, "history": history, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "best": best, "stale": stale, "epochs_done": epoch,
            "loader_rng": training.generator.get_state(), "torch_rng": torch.get_rng_state(),
        }, state_path)

    selected = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model_state_dict"])
    metrics, rows = validate(model, validation, device, config["image_size"], **loss_options)
    (output / "history.json").write_text(json.dumps(history, indent=2))
    (output / "validation.json").write_text(json.dumps({"epoch": selected["epoch"], **metrics}, indent=2))
    (output / "validation_images.json").write_text(json.dumps(rows))
    figure, axes = plt.subplots(1, 2, figsize=(9, 3))
    epochs = [r["epoch"] for r in history]
    axes[0].plot(epochs, [r["train_loss"] for r in history], marker=".", label="train")
    # Older runs resumed from a saved history may not have a validation loss.
    if all("val_loss" in r for r in history):
        axes[0].plot(epochs, [r["val_loss"] for r in history], marker=".", label="validation")
        axes[0].legend()
    axes[1].plot(epochs, [r["dice_positive"] for r in history], marker=".")
    for axis, title in zip(axes, ("Loss", "Dice validation")):
        axis.set(xlabel="Époque", title=title)
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output / "training_curves.png", dpi=145)
    plt.close(figure)


if __name__ == "__main__":
    main()
