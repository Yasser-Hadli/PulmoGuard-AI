"""Validated, lazy image/mask dataset shared by all vision tasks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .preprocessing import index_dicoms, read_dicom, resize
from .verification_masques import merge_masks


def load_annotations(path: str | Path) -> dict[str, list[str]]:
    frame = pd.read_csv(path, dtype=str)
    frame.columns = frame.columns.str.strip()
    required = {"ImageId", "EncodedPixels"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Annotation CSV must contain {sorted(required)}")
    for column in required:
        frame[column] = frame[column].str.strip()
        if frame[column].isna().any() or frame[column].eq("").any():
            raise ValueError(f"Missing values in annotation column {column}")
    groups = frame.groupby("ImageId", sort=False)["EncodedPixels"].agg(list).to_dict()
    for image_id, annotations in groups.items():
        if "-1" in annotations and any(value != "-1" for value in annotations):
            raise ValueError(f"Contradictory annotations for {image_id}")
    return groups


def load_splits(directory: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(directory)
    splits: dict[str, pd.DataFrame] = {}
    seen: set[str] = set()
    for name in ("train", "val", "test"):
        frame = pd.read_csv(root / f"{name}.csv", dtype=str)
        required = {"ImageId", "positive"}
        if not required.issubset(frame.columns) or frame.empty:
            raise ValueError(f"Invalid split: {name}")
        if frame.ImageId.isna().any() or frame.ImageId.duplicated().any():
            raise ValueError(f"Missing or duplicate IDs in {name}")
        if not frame.positive.isin(["True", "False"]).all():
            raise ValueError(f"Invalid labels in {name}")
        current = set(frame.ImageId)
        if seen & current:
            raise ValueError("Image leakage between splits")
        seen |= current
        splits[name] = frame
    return splits


class SegmentationDataset:
    """Load one DICOM and its merged mask only when requested."""

    def __init__(
        self,
        split: str,
        *,
        dicom_dir: str | Path,
        annotations_csv: str | Path,
        splits_dir: str | Path,
        size: int = 256,
        paths: dict[str, Path] | None = None,
        annotations: dict[str, list[str]] | None = None,
        splits: dict[str, pd.DataFrame] | None = None,
    ) -> None:
        self.paths = index_dicoms(dicom_dir) if paths is None else paths
        self.annotations = load_annotations(annotations_csv) if annotations is None else annotations
        self.splits = load_splits(splits_dir) if splits is None else splits
        if split not in self.splits:
            raise ValueError(f"Unknown split: {split}")
        self.rows = self.splits[split].reset_index(drop=True)
        self.size = size
        for row in self.rows.itertuples(index=False):
            if row.ImageId not in self.paths or row.ImageId not in self.annotations:
                raise ValueError(f"Missing DICOM or annotation for {row.ImageId}")
            positive = any(value != "-1" for value in self.annotations[row.ImageId])
            if positive != (row.positive == "True"):
                raise ValueError(f"Label mismatch for {row.ImageId}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows.iloc[index]
        image, original_shape = read_dicom(self.paths[row.ImageId])
        mask = merge_masks(self.annotations[row.ImageId], original_shape)
        if bool(mask.any()) != (row.positive == "True"):
            raise ValueError(f"Mask/label mismatch for {row.ImageId}")
        return {
            "ImageId": row.ImageId,
            "image": resize(image, self.size)[None, ...],
            "mask": resize(mask, self.size, mask=True)[None, ...],
            "original_shape": original_shape,
        }
