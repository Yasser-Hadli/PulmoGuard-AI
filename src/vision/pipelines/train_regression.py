"""Train a surface regressor on V3B features or fine-tune its last block."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from ..config import VisionPaths
from ..data.classification import manifest_class_balance, training_class_balance
from ..data.dataloaders import make_loader
from ..models.classifier import build_classifier
from ..training.engine import select_device, set_reproducible_seed


def build_regressor(source):
    if "input_strategy" in source:
        model = build_classifier(
            "resnet18", pretrained=False, input_strategy=source["input_strategy"],
            dropout=0, freeze_backbone=True,
        )
        model.backbone.fc = nn.Linear(model.backbone.fc[-1].in_features, 1)
        model.load_state_dict(source["model_state_dict"])
        return model
    settings = source["config"]["model"]
    model = build_classifier(
        settings["name"], pretrained=False, input_strategy=settings["input_strategy"],
        dropout=float(settings["dropout"]), freeze_backbone=True,
    )
    model.load_state_dict(source["model_state_dict"])
    model.backbone.fc = nn.Linear(model.backbone.fc[-1].in_features, 1)
    return model


@torch.inference_mode()
def validate(model, loader, device, small_cutoff):
    model.eval()
    rows = []
    for batch in loader:
        predictions = model(batch["image"].to(device)).clamp(0, 100).cpu().tolist()
        rows.extend(zip(batch["ImageId"], batch["target"].tolist(), predictions))
    frame = pd.DataFrame(rows, columns=["image_id", "target_pct", "prediction_pct"])
    frame["error_pp"] = frame.prediction_pct - frame.target_pct
    error = frame.error_pp.abs()
    positive = frame.target_pct > 0
    small = positive & (frame.target_pct <= small_cutoff)
    positive_mae, negative_mae = float(error[positive].mean()), float(error[~positive].mean())
    scores = {
        "mae_pp": float(error.mean()),
        "mae_positive_pp": positive_mae,
        "mae_negative_pp": negative_mae,
        "mae_small_pp": float(error[small].mean()) if small.any() else None,
        "bias_positive_pp": float(frame.error_pp[positive].mean()),
        "balanced_mae_pp": (positive_mae + negative_mae) / 2,
        "positive_images": int(positive.sum()),
        "negative_images": int((~positive).sum()),
        "small_positive_images": int(small.sum()),
    }
    return scores, frame


def save_atomic(value, destination):
    temporary = destination.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    paths = VisionPaths.from_env()
    paths.require_inputs()
    target_dir = paths.artifacts_dir / "targets"
    for split in ("train", "val"):
        if not (target_dir / f"regression_targets_{split}.csv").is_file():
            parser.error("Generate targets first with python -m src.vision.data.regression_targets")
    source_path = Path(config["source_checkpoint"])
    with source_path.open("rb") as source_file:
        source_hash = hashlib.file_digest(source_file, "sha256").hexdigest()
    device = select_device()
    set_reproducible_seed(config["seed"])
    source = torch.load(source_path, map_location="cpu", weights_only=True)
    if "input_strategy" in source:
        size, input_strategy = int(source["image_size"]), source["input_strategy"]
    else:
        size = int(source["config"]["data"]["image_size"])
        input_strategy = source["config"]["model"]["input_strategy"]
    model = build_regressor(source).to(device)
    del source
    options = {"paths": paths, "batch_size": config["batch_size"], "size": size, "seed": config["seed"],
               "num_workers": int(config.get("num_workers", 0))}
    manifest_value = config.get("train_manifest")
    if manifest_value:
        # Frozen augmented train set: no online augmentation, weight from the images trained on.
        train_manifest = paths.dataset_dir / Path(manifest_value).expanduser()
        training = make_loader("train", "regression", train_manifest=train_manifest, **options)
        weight = manifest_class_balance(training.dataset.rows.positive).positive_weight
        print(f"Train PNG : {train_manifest} · {len(training.dataset)} images · poids positifs {weight:.3f}",
              flush=True)
    else:
        training = make_loader("train", "regression", augment=True, **options)
        weight = training_class_balance(paths).positive_weight
    validation = make_loader("val", "regression", augment=False, **options)
    target_pct = pd.read_csv(target_dir / "regression_targets_train.csv").surface_pct
    small_cutoff = float(target_pct[target_pct > 0].quantile(1 / 3))
    layer4_lr = config.get("layer4_learning_rate")
    groups = [{"params": model.backbone.fc.parameters(), "lr": config["learning_rate"]}]
    if layer4_lr is not None:
        model.backbone.layer4.requires_grad_(True)
        groups.append({"params": model.backbone.layer4.parameters(), "lr": layer4_lr})
    optimizer = torch.optim.AdamW(groups)
    output = paths.artifacts_dir / "regression" / config["output_name"]
    checkpoint = Path("models/regression") / config["output_name"] / "resnet18_best.pt"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    state = output / "training_state.pt"
    history, best, stale = [], float("inf"), 0
    if state.exists():
        previous = torch.load(state, map_location="cpu", weights_only=True)
        if previous["config"] != config or previous["source_sha256"] != source_hash:
            raise ValueError("Existing run uses a different configuration or source checkpoint")
        model.backbone.fc.load_state_dict(previous["head"])
        if layer4_lr is not None:
            model.backbone.layer4.load_state_dict(previous["layer4"])
        optimizer.load_state_dict(previous["optimizer"])
        history, best, stale = previous["history"], previous["best"], previous["stale"]
        training.generator.set_state(previous["loader_rng"])
        torch.set_rng_state(previous["cpu_rng"])
        print(f"Reprise après l’époque {len(history)}", flush=True)
    blocks = "sortie + layer4" if layer4_lr is not None else "sortie"
    print(f"Régression · {device.type} · {size}×{size} · entraînable : {blocks}", flush=True)
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        if stale >= config["patience"]:
            break
        model.train()
        total, normalizer = 0.0, 0.0
        for index, batch in enumerate(training, 1):
            target = batch["target"].to(device)
            prediction = model(batch["image"].to(device))
            weights = torch.where(target > 0, weight, 1.0)
            losses = F.huber_loss(prediction, target, delta=config["huber_delta_pp"], reduction="none")
            weighted_sum = (losses * weights).sum()
            count = weights.sum()
            optimizer.zero_grad(set_to_none=True)
            (weighted_sum / count).backward()
            optimizer.step()
            total += float(weighted_sum.detach())
            normalizer += float(count)
            if index % 50 == 0 or index == len(training):
                print(f"Époque {epoch} · {index}/{len(training)} · perte {total / normalizer:.4f}", flush=True)
        metrics, _ = validate(model, validation, device, small_cutoff)
        if not torch.isfinite(torch.tensor(metrics["balanced_mae_pp"])):
            raise RuntimeError("Non-finite validation MAE")
        history.append({"epoch": epoch, "train_loss": total / normalizer, **metrics})
        if metrics["balanced_mae_pp"] < best:
            best, stale = metrics["balanced_mae_pp"], 0
            save_atomic({
                "model_state_dict": model.state_dict(), "epoch": epoch, "validation": metrics,
                "config": config, "source_sha256": source_hash, "image_size": size,
                "input_strategy": input_strategy, "small_cutoff_pct": small_cutoff,
            }, checkpoint)
        else:
            stale += 1
        resume_data = {
            "config": config, "source_sha256": source_hash, "head": model.backbone.fc.state_dict(),
            "optimizer": optimizer.state_dict(), "history": history, "best": best, "stale": stale,
            "loader_rng": training.generator.get_state(), "cpu_rng": torch.get_rng_state(),
        }
        if layer4_lr is not None:
            resume_data["layer4"] = model.backbone.layer4.state_dict()
        save_atomic(resume_data, state)
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps(history[-1]), flush=True)

    selected = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model_state_dict"])
    metrics, predictions = validate(model, validation, device, small_cutoff)
    predictions.to_csv(output / "validation_predictions.csv", index=False)
    (output / "validation.json").write_text(json.dumps({
        "epoch": selected["epoch"], "split": "val", "small_cutoff_pct": small_cutoff, **metrics,
    }, indent=2) + "\n")
    print(f"Meilleur checkpoint : {checkpoint} · époque {selected['epoch']}\n{output / 'validation.json'}")


if __name__ == "__main__":
    main()
