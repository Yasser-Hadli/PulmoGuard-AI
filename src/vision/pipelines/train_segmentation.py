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
from ..models.unet import UNet
from ..training.engine import select_device, set_reproducible_seed


def segmentation_loss(logits, masks):
    probabilities = logits.sigmoid().flatten(1)
    labels = masks.flatten(1)
    overlap = 2 * (probabilities * labels).sum(1) + 1
    volume = probabilities.sum(1) + labels.sum(1) + 1
    return F.binary_cross_entropy_with_logits(logits, masks) + 1 - (overlap / volume).mean()


def validate(model, loader, device, size, threshold=0.5):
    rows = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            if images.shape[-1] != size:
                images = F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)
            scores = model(images).sigmoid()
            if scores.shape[-2:] != batch["target"].shape[-2:]:
                scores = F.interpolate(scores, size=batch["target"].shape[-2:], mode="bilinear", align_corners=False)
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
    paths = VisionPaths.from_env()
    paths.require_inputs()
    output = paths.artifacts_dir / "segmentation" / config["output_name"]
    checkpoint = Path("models/segmentation") / config["output_name"] / "unet_best.pt"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    state_path = output / "training_state.pt"
    device = select_device()
    set_reproducible_seed(config["seed"])
    model = UNet(config["width"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    loader_options = {"paths": paths, "batch_size": config["batch_size"], "seed": config["seed"]}
    training = make_loader("train", "segmentation", size=config["image_size"], augment=True, **loader_options)
    validation = make_loader("val", "segmentation", size=config["evaluation_size"], augment=False, **loader_options)
    history = []
    best, stale = -1.0, 0
    if state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("The existing segmentation run uses another configuration.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        best, stale, history = saved["best"], saved["stale"], saved["history"]
        training.generator.set_state(saved["loader_rng"])
        torch.set_rng_state(saved["torch_rng"])
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        if stale >= config["patience"]:
            break
        model.train()
        total, count = 0.0, 0
        for index, batch in enumerate(training, 1):
            images, masks = batch["image"].to(device), batch["target"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(images), masks)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(images)
            count += len(images)
            if index % 50 == 0 or index == len(training):
                print(f"Époque {epoch} · entraînement {index}/{len(training)} · loss {total / count:.4f}", flush=True)
        metrics, _ = validate(model, validation, device, config["image_size"])
        result = {"epoch": epoch, "train_loss": total / count, **metrics}
        history.append(result)
        if metrics["dice_positive"] > best:
            best, stale = metrics["dice_positive"], 0
            atomic_save({"model_state_dict": model.state_dict(), "config": config,
                         "epoch": epoch, "validation": metrics}, checkpoint)
        else:
            stale += 1
        atomic_save({
            "config": config, "history": history, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "best": best, "stale": stale,
            "loader_rng": training.generator.get_state(), "torch_rng": torch.get_rng_state(),
        }, state_path)
        print(json.dumps(result, ensure_ascii=False), flush=True)

    selected = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model_state_dict"])
    metrics, rows = validate(model, validation, device, config["image_size"])
    (output / "history.json").write_text(json.dumps(history, indent=2))
    (output / "validation.json").write_text(json.dumps({"epoch": selected["epoch"], **metrics}, indent=2))
    (output / "validation_images.json").write_text(json.dumps(rows))
    figure, axes = plt.subplots(1, 2, figsize=(9, 3))
    for axis, key, title in zip(axes, ("train_loss", "dice_positive"), ("Loss train", "Dice validation")):
        axis.plot([r["epoch"] for r in history], [r[key] for r in history], marker=".")
        axis.set(xlabel="Époque", title=title)
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output / "training_curves.png", dpi=145)
    plt.close(figure)


if __name__ == "__main__":
    main()
