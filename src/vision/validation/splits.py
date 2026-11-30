"""Validate split integrity, labels, and optional regression targets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def validate_split_tables(
    splits: dict[str, pd.DataFrame],
    annotations: dict[str, list[str]],
    dicoms: dict[str, Path],
    targets: dict[str, pd.DataFrame] | None = None,
) -> set[str]:
    seen: set[str] = set()
    for name in ("train", "val", "test"):
        if name not in splits:
            raise ValueError(f"Missing split: {name}")
        frame = splits[name]
        if frame.empty or not {"ImageId", "positive"}.issubset(frame.columns):
            raise ValueError(f"Invalid split table: {name}")
        if frame.ImageId.isna().any() or frame.ImageId.duplicated().any():
            raise ValueError(f"Missing or duplicate IDs in {name}")
        current = set(frame.ImageId)
        if seen & current:
            raise ValueError("Image leakage between splits")
        seen |= current
        for row in frame.itertuples(index=False):
            if row.ImageId not in annotations or row.ImageId not in dicoms:
                raise ValueError(f"Missing input for {row.ImageId}")
            expected = any(value != "-1" for value in annotations[row.ImageId])
            if row.positive not in ("True", "False") or expected != (row.positive == "True"):
                raise ValueError(f"Invalid label for {row.ImageId}")

        if targets is not None:
            target = targets[name]
            required = {"ImageId", "positive", "mask_pixels", "total_pixels", "surface_pct"}
            if not required.issubset(target.columns) or target[list(required)].isna().any().any():
                raise ValueError(f"Invalid target columns for {name}")
            if target.ImageId.duplicated().any() or set(target.ImageId) != current:
                raise ValueError(f"Target coverage mismatch for {name}")
            mask_pixels = pd.to_numeric(target.mask_pixels)
            total_pixels = pd.to_numeric(target.total_pixels)
            surface = pd.to_numeric(target.surface_pct)
            if (
                (mask_pixels < 0).any()
                or (total_pixels <= 0).any()
                or (mask_pixels > total_pixels).any()
                or not np.allclose(surface, 100 * mask_pixels / total_pixels)
            ):
                raise ValueError(f"Invalid regression values for {name}")
    if seen != set(annotations):
        raise ValueError("Splits do not cover all annotated images")
    return seen
