"""Export offline CLAHE variants of train radiographs and their aligned masks."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..config import VisionPaths
from ..data.annotations import merge_masks
from ..data.datasets import load_annotations, load_splits
from ..data.dicom import index_dicoms, read_dicom


def transform_geometry(image, mask, rng, *, rotation_only=False):
    height, width = image.shape
    x, y, box_width, box_height = cv2.boundingRect(mask)
    corners = np.array([[[x, y], [x + box_width - 1, y],
                         [x, y + box_height - 1], [x + box_width - 1, y + box_height - 1]]],
                       dtype=np.float32)
    for _ in range(64):
        if rotation_only:
            angle = float(rng.choice([-1, 1]) * rng.uniform(1.0, 5.0))
            zoom = 1.0
        else:
            angle = float(rng.uniform(-5.0, 5.0))
            zoom = float(rng.uniform(0.95, 1.05))
        matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, zoom)
        if box_width:
            points = cv2.transform(corners, matrix)[0]
            if (points < 0).any() or (points > [width - 1, height - 1]).any():
                continue
        transformed_mask = cv2.warpAffine(mask, matrix, (width, height), flags=cv2.INTER_NEAREST)
        if box_width and not transformed_mask.any():
            continue
        transformed_image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR)
        return transformed_image, transformed_mask, angle, zoom
    if rotation_only:
        # Retain annotations that touch the border even if neither rotation direction fits.
        cosine, sine = np.abs(matrix[0, :2])
        out_width = int(np.ceil(width * cosine + height * sine))
        out_height = int(np.ceil(height * cosine + width * sine))
        matrix[:, 2] += [(out_width - width) / 2, (out_height - height) / 2]
        size = (out_width, out_height)
        return (
            cv2.warpAffine(image, matrix, size, flags=cv2.INTER_LINEAR),
            cv2.warpAffine(mask, matrix, size, flags=cv2.INTER_NEAREST),
            angle,
            zoom,
        )
    raise ValueError("Unable to sample geometry that preserves the annotated region")


def export_one(task, *, dicoms, annotations, destination, seed, paired_rotation=False):
    index, image_id, positive, apply_geometry = task
    image, shape = read_dicom(dicoms[image_id])
    mask = np.ascontiguousarray(merge_masks(annotations[image_id], shape))
    source_area = np.count_nonzero(mask)
    if bool(source_area) != positive:
        raise ValueError(f"Mask/label mismatch for {image_id}")
    image = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
        (image * 255).round().astype(np.uint8)
    )
    variants = (("clahe", False), ("clahe_rotation", True)) if paired_rotation else (("", apply_geometry),)
    rows = []
    for variant, geometry in variants:
        pixels, target = image, mask
        angle, zoom = 0.0, 1.0
        if geometry:
            rng = np.random.default_rng([seed, index])
            pixels, target, angle, zoom = transform_geometry(image, mask, rng, rotation_only=paired_rotation)
        if bool(target.any()) != positive:
            raise ValueError(f"Transformed mask/label mismatch for {image_id}")
        variant_id = f"{image_id}_{variant}" if paired_rotation else image_id
        image_path = f"images/{variant_id}.png"
        mask_path = f"masks/{variant_id}.png"
        for path, values in ((image_path, pixels), (mask_path, target * 255)):
            if not cv2.imwrite(str(destination / path), values, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Unable to write {path}")
        row = {
            "ImageId": variant_id, "split": "train", "positive": positive, "image_path": image_path,
            "mask_path": mask_path, "clahe": True, "geometry": geometry,
            "rotation_degrees": angle, "zoom_factor": zoom, "height": target.shape[0], "width": target.shape[1],
            "original_surface_pct": 100 * source_area / mask.size,
            "exported_mask_surface_pct": 100 * np.count_nonzero(target) / target.size,
        }
        if paired_rotation:
            row.update(source_image_id=image_id, variant=variant, frame_expanded=target.shape != shape)
        rows.append(row)
    return rows


def write_clahe_only_manifest(dataset: Path) -> None:
    with (dataset / "manifest.csv").open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fields = [name for name in reader.fieldnames if name != "source_image_id"]
        with (dataset / "manifest_clahe_only.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for row in reader:
                if row["variant"] == "clahe":
                    row["ImageId"] = row.pop("source_image_id")
                    writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--paired-rotation", action="store_true",
                        help="Export CLAHE and CLAHE with rotation for every train radio")
    args = parser.parse_args()
    destination = args.output.expanduser().resolve()
    if destination.exists():
        parser.error(f"Output already exists: {destination}")
    paths = VisionPaths.from_env()
    paths.require_inputs()
    train = load_splits(paths.splits_dir)["train"]
    dicoms = index_dicoms(paths.dicom_dir)
    annotations = load_annotations(paths.annotations_csv)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(args.seed)
    geometry = set()
    counts = {}
    for label, group in train.groupby("positive"):
        if args.paired_rotation:
            counts[label.lower()] = {"total": 2 * len(group), "clahe_only": len(group),
                                     "clahe_rotation": len(group)}
            continue
        count = round(len(group) * 0.30)
        geometry.update(rng.choice(group.index, size=count, replace=False).tolist())
        counts[label.lower()] = {"total": len(group), "clahe_only": len(group) - count,
                                 "clahe_rotation_zoom": count}
    tasks = [(i, row.ImageId, row.positive == "True", i in geometry)
             for i, row in enumerate(train.itertuples(index=False))]

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        staging = Path(temp) / "dataset"
        (staging / "images").mkdir(parents=True)
        (staging / "masks").mkdir()

        def export(task):
            return export_one(task, dicoms=dicoms, annotations=annotations, destination=staging,
                              seed=args.seed, paired_rotation=args.paired_rotation)

        expanded_frames = 0
        with (staging / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for number, rows in enumerate(pool.map(export, tasks), start=1):
                    if number == 1:
                        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                        writer.writeheader()
                    writer.writerows(rows)
                    expanded_frames += sum(row.get("frame_expanded", False) for row in rows)
                    if number % 500 == 0 or number == len(tasks):
                        print(f"{number}/{len(tasks)} radios exportées", flush=True)

        summary = {"split": "train", "source_split": str(paths.splits_dir / "train.csv"),
                   "seed": args.seed, "total": len(tasks), "clahe_only": len(tasks) - len(geometry),
                   "clahe_rotation_zoom": len(geometry), "by_label": counts,
                   "clahe": {"clip_limit": 2.0, "tile_grid": [8, 8]},
                   "rotation_degrees": [-5, 5], "zoom_factor": [0.95, 1.05],
                   "image_format": "8-bit grayscale PNG at original dimensions",
                   "mask_format": "binary PNG (0 background, 255 foreground)"}
        if args.paired_rotation:
            write_clahe_only_manifest(staging)
            summary.pop("clahe_rotation_zoom")
            summary.update(total=2 * len(tasks), source_images=len(tasks), clahe_only=len(tasks),
                           clahe_rotation=len(tasks), rotation_degrees=[[-5, -1], [1, 5]],
                           zoom_factor=[1.0, 1.0], expanded_frames=expanded_frames,
                           image_format="8-bit grayscale PNG")
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(destination)
    print(destination)


if __name__ == "__main__":
    main()
