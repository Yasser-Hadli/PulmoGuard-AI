"""Create reproducible, stratified train/validation/test partitions."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import VisionPaths


def build_splits(
    annotations_csv: str | Path,
    output_dir: str | Path,
    *,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    frame = pd.read_csv(annotations_csv)
    frame.columns = frame.columns.str.strip()
    if not {"ImageId", "EncodedPixels"}.issubset(frame.columns):
        raise ValueError("Annotation CSV requires ImageId and EncodedPixels")
    frame["positive"] = (
        frame["EncodedPixels"].fillna("-1").astype(str).str.strip().ne("-1")
    )
    images = frame.groupby("ImageId", as_index=False)["positive"].max()
    train, remainder = train_test_split(
        images,
        test_size=0.30,
        stratify=images["positive"],
        random_state=random_state,
    )
    validation, test = train_test_split(
        remainder,
        test_size=0.50,
        stratify=remainder["positive"],
        random_state=random_state,
    )
    splits = {"train": train, "val": validation, "test": test}
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        split.sort_values("ImageId").to_csv(destination / f"{name}.csv", index=False)
    return splits


def main() -> None:
    paths = VisionPaths.from_env()
    paths.require_inputs()
    splits = build_splits(paths.annotations_csv, paths.splits_dir)
    for name, frame in splits.items():
        print(f"{name}: {len(frame)} images, {int(frame.positive.sum())} positives")


if __name__ == "__main__":
    main()
