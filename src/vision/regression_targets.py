"""Generate pixel-area regression targets from reference masks."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pydicom

from .config import VisionPaths
from .preprocessing import index_dicoms
from .segmentation_dataset import load_annotations, load_splits
from .verification_masques import merge_masks


def compute_target(annotations: list[str], shape: tuple[int, int]) -> dict[str, object]:
    mask = merge_masks(annotations, shape)
    mask_pixels = int(mask.sum())
    positive = any(annotation != "-1" for annotation in annotations)
    if positive != bool(mask_pixels):
        raise ValueError("Annotation presence and decoded mask disagree")
    return {
        "positive": positive,
        "mask_pixels": mask_pixels,
        "total_pixels": int(mask.size),
        "surface_pct": 100.0 * mask_pixels / mask.size,
    }


def generate_targets(paths: VisionPaths) -> dict[str, Path]:
    paths.require_inputs()
    dicoms = index_dicoms(paths.dicom_dir)
    annotations = load_annotations(paths.annotations_csv)
    splits = load_splits(paths.splits_dir)
    expected_ids = set().union(*(set(frame.ImageId) for frame in splits.values()))
    if expected_ids != set(annotations):
        raise ValueError("Splits must cover every annotated image exactly once")

    output_dir = paths.artifacts_dir / "targets"
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    combined: list[pd.DataFrame] = []
    for name, frame in splits.items():
        rows: list[dict[str, object]] = []
        for row in frame.itertuples(index=False):
            if row.ImageId not in dicoms:
                raise ValueError(f"Missing DICOM for {row.ImageId}")
            dataset = pydicom.dcmread(dicoms[row.ImageId], stop_before_pixels=True)
            values = compute_target(
                annotations[row.ImageId], (int(dataset.Rows), int(dataset.Columns))
            )
            if values["positive"] != (row.positive == "True"):
                raise ValueError(f"Split label mismatch for {row.ImageId}")
            rows.append({"ImageId": row.ImageId, **values})
        result = pd.DataFrame(rows)
        destination = output_dir / f"regression_targets_{name}.csv"
        result.to_csv(destination, index=False)
        outputs[name] = destination
        combined.append(result)

    full = pd.concat(combined, ignore_index=True)
    positive_surfaces = full.loc[full.positive, "surface_pct"]
    stats = {
        "images": int(len(full)),
        "positives": int(full.positive.sum()),
        "negatives": int((~full.positive).sum()),
        "maximum_pct": float(full.surface_pct.max()),
        "positive_mean_pct": float(positive_surfaces.mean()),
        "positive_median_pct": float(positive_surfaces.median()),
    }
    (output_dir / "regression_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return outputs


def main() -> None:
    outputs = generate_targets(VisionPaths.from_env())
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
