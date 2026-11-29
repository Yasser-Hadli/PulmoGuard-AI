"""PyTorch datasets and loaders for classification, segmentation, and regression."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .config import VisionPaths
from .segmentation_dataset import SegmentationDataset


class PulmoDataset(Dataset):
    def __init__(
        self,
        split: str,
        task: str,
        *,
        paths: VisionPaths,
        size: int = 256,
        augment: bool = False,
        dicom_paths: dict[str, Path] | None = None,
        annotations: dict[str, list[str]] | None = None,
        splits: dict[str, pd.DataFrame] | None = None,
    ) -> None:
        if task not in {"classification", "segmentation", "regression"}:
            raise ValueError(f"Unknown vision task: {task}")
        if augment and split != "train":
            raise ValueError("Augmentation is allowed only for the training split")
        self.base = SegmentationDataset(
            split,
            dicom_dir=paths.dicom_dir,
            annotations_csv=paths.annotations_csv,
            splits_dir=paths.splits_dir,
            size=size,
            paths=dicom_paths,
            annotations=annotations,
            splits=splits,
        )
        self.task = task
        self.augment = augment
        self.regression_targets: dict[str, float] | None = None
        if task == "regression":
            target_path = paths.artifacts_dir / "targets" / f"regression_targets_{split}.csv"
            frame = pd.read_csv(target_path, dtype={"ImageId": str})
            if frame.ImageId.duplicated().any() or set(frame.ImageId) != set(self.base.rows.ImageId):
                raise ValueError("Regression target coverage does not match the split")
            if frame.surface_pct.isna().any() or not frame.surface_pct.between(0, 100).all():
                raise ValueError("Invalid regression target values")
            self.regression_targets = frame.set_index("ImageId").surface_pct.to_dict()

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.base[index]
        image = torch.from_numpy(np.ascontiguousarray(sample["image"])).float()
        mask = torch.from_numpy(np.ascontiguousarray(sample["mask"])).float()
        if self.augment:
            gain = 0.95 + 0.10 * torch.rand(())
            offset = -0.02 + 0.04 * torch.rand(())
            image = (image * gain + offset).clamp(0, 1)

        if self.task == "classification":
            label = self.base.rows.iloc[index].positive == "True"
            target = torch.tensor(float(label), dtype=torch.float32)
        elif self.task == "segmentation":
            target = mask
        else:
            assert self.regression_targets is not None
            target = torch.tensor(
                self.regression_targets[str(sample["ImageId"])], dtype=torch.float32
            )
        return {
            "ImageId": sample["ImageId"],
            "image": image,
            "target": target,
            "original_shape": torch.tensor(sample["original_shape"], dtype=torch.int64),
        }


def make_loader(
    split: str,
    task: str,
    *,
    paths: VisionPaths,
    batch_size: int = 16,
    size: int = 256,
    shuffle: bool | None = None,
    num_workers: int = 0,
    seed: int = 42,
    augment: bool = False,
) -> DataLoader:
    dataset = PulmoDataset(split, task, paths=paths, size=size, augment=augment)
    if shuffle is None:
        shuffle = split == "train"
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )
