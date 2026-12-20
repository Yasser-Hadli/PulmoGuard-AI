"""Export an enlarged train split for U-Net V7a and V7b: every original plus random copies.

Geometry (rotation, zoom, shift) is drawn once and applied to the radiograph and
its mask together. Brightness and contrast only touch the radiograph. When more
than ``max_mask_outside`` of the annotated area would leave the frame, the
geometry is drawn again over the full range. Validation and test are never read.

The images are generated once. ``manifest.csv`` lists every file; each entry of
``manifests`` in the configuration writes a subset keeping the first copies of
each class, so V7a and V7b share the same files.

Usage:
    python -m src.vision.pipelines.export_augmented_dataset --preview artifacts/vision/augmentation_v7/preview.png
    python -m src.vision.pipelines.export_augmented_dataset
    python -m src.vision.pipelines.export_augmented_dataset --verify
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from ..config import VisionPaths
from ..data.annotations import merge_masks
from ..data.augmentation import AugmentationSettings
from ..data.datasets import load_annotations, load_splits
from ..data.dicom import index_dicoms, read_dicom

GEOMETRY_KEYS = ("rotation_degrees", "zoom_factor", "shift_x", "shift_y")
IDENTITY = {"brightness_factor": 1.0, "contrast_factor": 1.0, "rotation_degrees": 0.0,
            "zoom_factor": 1.0, "shift_x": 0.0, "shift_y": 0.0,
            "geometry_draws": 0, "mask_outside_pct": 0.0}


def load_settings(path: Path) -> dict:
    """Read and validate the augmentation configuration."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "clahe" in config:
        raise ValueError("CLAHE is not allowed in the V7 augmentation")
    config["settings"] = AugmentationSettings.from_mapping(config)
    _check_copies(config["copies"], "copies")
    if not config.get("manifests"):
        raise ValueError("At least one manifest must be configured")
    for name, subset in config["manifests"].items():
        _check_copies(subset, f"manifests.{name}")
        if any(subset[key] > config["copies"][key] for key in ("positive", "negative")):
            raise ValueError(f"manifests.{name} keeps more copies than generated")
        if not isinstance(subset.get("expected_total"), int):
            raise ValueError(f"manifests.{name}.expected_total must be an integer")
    if not 0 <= config["max_mask_outside"] < 1 or config["max_draws"] < 1:
        raise ValueError("Invalid max_mask_outside or max_draws")
    return config


def _check_copies(values: dict, where: str) -> None:
    for key in ("positive", "negative"):
        if not isinstance(values.get(key), int) or values[key] < 0:
            raise ValueError(f"{where}.{key} must be a non-negative integer")


def count_images(labels: list[bool], copies: dict) -> dict:
    """Images per class (originals included) when keeping ``copies`` per class."""
    positives = sum(labels)
    negatives = len(labels) - positives
    counts = {"positive": positives * (1 + copies["positive"]),
              "negative": negatives * (1 + copies["negative"])}
    return {**counts, "total": counts["positive"] + counts["negative"]}


def check_manifest_totals(labels: list[bool], config: dict) -> dict:
    """Expected counts of every configured manifest; raise if a total differs."""
    expected = {}
    for name, subset in config["manifests"].items():
        counts = count_images(labels, subset)
        if counts["total"] != subset["expected_total"]:
            raise ValueError(f"{name} gives {counts['total']} images, expected {subset['expected_total']}")
        expected[name] = counts
    return expected


def select_rows(manifest: pd.DataFrame, subset: dict) -> pd.DataFrame:
    """Keep the original and the first copies of each class."""
    copy_index = manifest.copy_index.astype(int)
    limit = np.where(manifest.positive.astype(str) == "True", subset["positive"], subset["negative"])
    return manifest[copy_index <= limit]


def change_intensity(image: np.ndarray, rng: np.random.Generator, settings: AugmentationSettings):
    """Return a uint8 radiograph with random brightness and contrast."""
    brightness = float(rng.uniform(1 - settings.brightness, 1 + settings.brightness))
    contrast = float(rng.uniform(1 - settings.contrast, 1 + settings.contrast))
    pixels = image.astype(np.float32) * brightness
    mean = float(pixels.mean())
    pixels = (pixels - mean) * contrast + mean
    return pixels.round().clip(0, 255).astype(np.uint8), {
        "brightness_factor": brightness, "contrast_factor": contrast,
    }


def change_geometry(image, mask, rng, settings, *, max_outside=0.02, max_draws=200):
    """Apply one random rotation, zoom and shift to the radiograph and its mask.

    The mask is warped onto a padded canvas so the share that leaves the frame is
    measured exactly. A draw losing more than ``max_outside`` is redrawn over
    the full configured range.
    """
    height, width = mask.shape
    margin = math.ceil(0.25 * max(height, width))
    for draw in range(1, max_draws + 1):
        angle = float(rng.uniform(-settings.rotation_degrees, settings.rotation_degrees))
        zoom = float(rng.uniform(settings.scale_min, settings.scale_max))
        dx = float(rng.uniform(-1, 1) * settings.translate_fraction * width)
        dy = float(rng.uniform(-1, 1) * settings.translate_fraction * height)
        matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, zoom)
        matrix[:, 2] += (dx, dy)
        padded = matrix.copy()
        padded[:, 2] += margin
        canvas = cv2.warpAffine(mask, padded, (width + 2 * margin, height + 2 * margin),
                                flags=cv2.INTER_NEAREST)
        moved_mask = np.ascontiguousarray(canvas[margin:margin + height, margin:margin + width])
        total = np.count_nonzero(canvas)
        outside = 1 - np.count_nonzero(moved_mask) / total if total else 0.0
        if mask.any() and (total == 0 or outside > max_outside):
            continue
        moved_image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return moved_image, moved_mask, {
            "rotation_degrees": angle, "zoom_factor": zoom, "shift_x": dx, "shift_y": dy,
            "geometry_draws": draw, "mask_outside_pct": 100 * outside,
        }
    raise ValueError(f"No geometry kept {100 * (1 - max_outside):.0f}% of the mask in {max_draws} draws")


def build_variants(image, mask, *, copies, seed, settings, max_outside=0.02, max_draws=200):
    """Yield (copy index, radiograph, mask, parameters); index 0 is the untouched original."""
    yield 0, image, mask, dict(IDENTITY)
    for copy_index in range(1, copies + 1):
        rng = np.random.default_rng([*seed, copy_index])
        pixels, intensity = change_intensity(image, rng, settings)
        pixels, target, geometry = change_geometry(
            pixels, mask, rng, settings, max_outside=max_outside, max_draws=max_draws)
        yield copy_index, pixels, target, {**intensity, **geometry}


def save_preview(samples, path: Path) -> None:
    """Draw each radiograph next to its copies, with the mask outlined in red."""
    columns = max(len(variants) for _, variants in samples)
    figure, axes = plt.subplots(len(samples), columns, squeeze=False,
                                figsize=(3.2 * columns, 3.4 * len(samples)))
    for axis in axes.flat:
        axis.axis("off")
    for row, (image_id, variants) in zip(axes, samples):
        for axis, (copy_index, image, mask, values) in zip(row, variants):
            canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(canvas, contours, -1, (255, 0, 0), 6)
            axis.imshow(canvas)
            if copy_index == 0:
                title = f"original · {image_id[-12:]}"
            else:
                title = (f"copie {copy_index} · {values['rotation_degrees']:+.1f}° · "
                         f"x{values['zoom_factor']:.2f}\n"
                         f"décalage {values['shift_x']:+.0f},{values['shift_y']:+.0f} px · "
                         f"L{values['brightness_factor']:.2f} C{values['contrast_factor']:.2f}")
            axis.set_title(title, fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=90)
    plt.close(figure)


def _class_counts(manifest: pd.DataFrame) -> dict:
    counts = manifest.positive.map({"True": "positive", "False": "negative"}).value_counts().to_dict()
    return {**counts, "total": len(manifest)}


def verify_export(destination: Path, paths: VisionPaths, config: dict, *, workers: int = 8) -> dict:
    """Check totals, files, binary masks, labels and split isolation of an export."""
    manifest = pd.read_csv(destination / "manifest.csv", dtype=str)
    splits = load_splits(paths.splits_dir)
    train = splits["train"].set_index("ImageId")
    held_out = set(splits["val"].ImageId) | set(splits["test"].ImageId)
    labels = [value == "True" for value in train.positive]
    problems = []
    if manifest.ImageId.duplicated().any():
        problems.append("ImageId en double")
    leaked = held_out & set(manifest.source_image_id)
    if leaked:
        problems.append(f"{len(leaked)} radios de validation ou de test présentes")
    if set(manifest.source_image_id) != set(train.index):
        problems.append("Les radios d'origine ne correspondent pas au train")
    if not manifest.positive.eq(manifest.source_image_id.map(train.positive)).all():
        problems.append("Classe différente de la partition d'origine")
    if manifest.copy_index.eq("0").sum() != len(train):
        problems.append("Il ne faut qu'un original par radio du train")
    counts = {"manifest.csv": _class_counts(manifest)}
    expected = {"manifest.csv": count_images(labels, config["copies"])}
    expected.update(check_manifest_totals(labels, config))
    for name in config["manifests"]:
        subset = pd.read_csv(destination / name, dtype=str)
        counts[name] = _class_counts(subset)
        if not set(subset.ImageId) <= set(manifest.ImageId):
            problems.append(f"{name} contient des images absentes de manifest.csv")
        if not subset.equals(select_rows(manifest, config["manifests"][name]).reset_index(drop=True)):
            problems.append(f"{name} ne correspond pas aux copies configurées")
        leaked = held_out & set(subset.source_image_id)
        if leaked:
            problems.append(f"{name} : {len(leaked)} radios de validation ou de test présentes")
    for name, values in expected.items():
        if counts[name] != values:
            problems.append(f"{name} : totaux {counts[name]}, attendus {values}")

    def check(row):
        image = cv2.imread(str(destination / row.image_path), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(destination / row.mask_path), cv2.IMREAD_UNCHANGED)
        if image is None or mask is None:
            return f"{row.ImageId} : fichier manquant ou illisible"
        if image.ndim != 2 or image.dtype != np.uint8 or mask.shape != image.shape:
            return f"{row.ImageId} : format ou taille incorrects"
        if not np.isin(mask, (0, 255)).all():
            return f"{row.ImageId} : masque non binaire"
        if bool(mask.any()) != (row.positive == "True"):
            return f"{row.ImageId} : masque et classe incohérents"
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        file_problems = [p for p in pool.map(check, manifest.itertuples(index=False)) if p]
    problems += file_problems[:20]
    if len(file_problems) > 20:
        problems.append(f"... et {len(file_problems) - 20} autres fichiers en erreur")
    on_disk = {p.name for p in (destination / "images").iterdir()}
    listed = {Path(p).name for p in manifest.image_path}
    if on_disk != listed:
        problems.append(f"{len(on_disk ^ listed)} images présentes sur disque mais pas dans le manifest, ou l'inverse")
    return {"counts": counts, "expected": expected,
            "max_mask_outside_pct": float(manifest.mask_outside_pct.astype(float).max()),
            "max_geometry_draws": int(manifest.geometry_draws.astype(int).max()),
            "problems": problems, "ok": not problems}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/augmentation_v7.yaml"))
    parser.add_argument("--workers", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", type=Path,
                      help="Only draw ten positive radiographs with their copies into this PNG")
    mode.add_argument("--verify", action="store_true", help="Only check an existing export")
    args = parser.parse_args()
    config = load_settings(args.config)
    paths = VisionPaths.from_env()
    paths.require_inputs()
    destination = (paths.dataset_dir / config["output"]).resolve()
    if args.verify:
        report = verify_export(destination, paths, config, workers=args.workers)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        raise SystemExit(0 if report["ok"] else 1)
    if args.preview is None and destination.exists():
        parser.error(f"Output already exists: {destination}")

    train = load_splits(paths.splits_dir)["train"]
    labels = [value == "True" for value in train.positive]
    expected = check_manifest_totals(labels, config)
    plan = [config["copies"]["positive" if label else "negative"] for label in labels]
    dicoms = index_dicoms(paths.dicom_dir)
    annotations = load_annotations(paths.annotations_csv)
    cv2.setNumThreads(1)
    options = {"settings": config["settings"], "max_outside": config["max_mask_outside"],
               "max_draws": config["max_draws"]}
    tasks = [(index, image_id, positive, copies)
             for index, (image_id, positive, copies) in enumerate(zip(train.ImageId, labels, plan))]

    def variants_of(task):
        index, image_id, positive, copies = task
        pixels, shape = read_dicom(dicoms[image_id])
        mask = np.ascontiguousarray(merge_masks(annotations[image_id], shape)).astype(np.uint8)
        if bool(mask.any()) != positive:
            raise ValueError(f"Mask/label mismatch for {image_id}")
        image = (pixels * 255).round().astype(np.uint8)
        return build_variants(image, mask, copies=copies, seed=(config["seed"], index), **options)

    if args.preview is not None:
        positives = [task for task in tasks if task[2]]
        negatives = [task for task in tasks if not task[2]]
        rng = np.random.default_rng(config["seed"])
        chosen = [positives[i] for i in rng.choice(len(positives), 10, replace=False)]
        chosen += [negatives[i] for i in rng.choice(len(negatives), 2, replace=False)]
        save_preview([(task[1], list(variants_of(task))) for task in chosen], args.preview)
        print(args.preview)
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        staging = Path(temp) / "dataset"
        (staging / "images").mkdir(parents=True)
        (staging / "masks").mkdir()

        def export(task):
            _, image_id, positive, _ = task
            rows = []
            for copy_index, image, mask, values in variants_of(task):
                if bool(mask.any()) != positive:
                    raise ValueError(f"Transformed mask/label mismatch for {image_id}")
                name = f"{image_id}_{copy_index}"
                row = {"ImageId": name, "source_image_id": image_id, "copy_index": copy_index,
                       "split": "train", "positive": positive,
                       "image_path": f"images/{name}.png", "mask_path": f"masks/{name}.png",
                       **values, "surface_pct": 100 * np.count_nonzero(mask) / mask.size}
                for path, array in ((row["image_path"], image), (row["mask_path"], mask * 255)):
                    if not cv2.imwrite(str(staging / path), array, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise OSError(f"Unable to write {path}")
                rows.append(row)
            return rows

        counts = Counter()
        with (staging / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
            writer = None
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for number, rows in enumerate(pool.map(export, tasks), start=1):
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                        writer.writeheader()
                    writer.writerows(rows)
                    counts["positive" if rows[0]["positive"] else "negative"] += len(rows)
                    if number % 500 == 0 or number == len(tasks):
                        print(f"{number}/{len(tasks)} radios traitées", flush=True)
        total = sum(counts.values())
        full = count_images(labels, config["copies"])
        if total != full["total"]:
            raise ValueError(f"Exported {total} images, expected {full['total']}")
        manifest = pd.read_csv(staging / "manifest.csv", dtype=str)
        for name, subset in config["manifests"].items():
            rows = select_rows(manifest, subset)
            if len(rows) != subset["expected_total"]:
                raise ValueError(f"{name} has {len(rows)} rows, expected {subset['expected_total']}")
            rows.to_csv(staging / name, index=False)
        summary = {key: value for key, value in config.items() if key != "settings"}
        summary.update(split="train", source_images=len(tasks), total=total, by_class=dict(counts),
                       manifest_counts=expected,
                       image_format="8-bit grayscale PNG at original dimensions",
                       mask_format="binary PNG (0 background, 255 foreground)")
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(destination)
    print(json.dumps(summary, indent=2))
    print(destination)


if __name__ == "__main__":
    main()
