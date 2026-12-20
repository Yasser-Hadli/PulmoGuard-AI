"""PyTorch datasets and loaders for classification, segmentation, and regression."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..config import VisionPaths
from .augmentation import AugmentationSettings, augment_image_and_mask
from .datasets import SegmentationDataset, load_splits
from .dicom import resize


class PulmoDataset(Dataset):
    def __init__(
        self,
        split: str,
        task: str,
        *,
        paths: VisionPaths,
        size: int = 256,
        augment: bool = False,
        augmentation: dict[str, object] | None = None,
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
        settings = dict(augmentation or {})
        clahe = settings.pop("clahe", None)
        self.augmentation = (
            AugmentationSettings.from_mapping(settings) if settings else None
        )
        self.clahe = None
        if self.augment and clahe is not None:
            import cv2

            self.clahe_probability = float(clahe["probability"])
            clip_limit = float(clahe["clip_limit"])
            tile_size = int(clahe["tile_size"])
            if not 0 <= self.clahe_probability <= 1 or clip_limit <= 0 or tile_size < 1:
                raise ValueError("Invalid CLAHE probability, clip limit or tile size")
            self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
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
            if self.clahe is not None and torch.rand(()) < self.clahe_probability:
                pixels = (image[0].clamp(0, 1).numpy() * 255).round().astype(np.uint8)
                image = torch.from_numpy(self.clahe.apply(pixels)).unsqueeze(0).float() / 255
            if self.augmentation is None:
                gain = 0.95 + 0.10 * torch.rand(())
                offset = -0.02 + 0.04 * torch.rand(())
                image = (image * gain + offset).clamp(0, 1)
            else:
                image, mask = augment_image_and_mask(
                    image, mask, self.augmentation
                )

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


class ExportedVisionTrain(Dataset):
    """Read frozen training variants in the order of the original train split."""

    def __init__(self, manifest: Path, paths: VisionPaths, size: int, task: str) -> None:
        self.root = manifest.parent
        self.size = size
        rows = pd.read_csv(manifest, dtype=str)
        if task not in {"classification", "segmentation", "regression"}:
            raise ValueError(f"Unknown vision task: {task}")
        self.task = task
        required = {"ImageId", "split", "positive", "image_path"}
        if task == "segmentation":
            required.add("mask_path")
        if task == "regression":
            # Surface of the transformed mask, in % of the frame (same definition
            # as src.vision.data.regression_targets on the original radiograph).
            required.add("surface_pct")
        if not required.issubset(rows.columns) or rows[list(required)].isna().any().any():
            raise ValueError("Invalid exported training manifest")
        if rows.ImageId.duplicated().any() or not rows.split.eq("train").all():
            raise ValueError("The exported manifest must contain unique train images")
        train = load_splits(paths.splits_dir)["train"].set_index("ImageId")
        source_column = "source_image_id" if "source_image_id" in rows else "ImageId"
        if set(rows[source_column]) != set(train.index):
            raise ValueError("The exported manifest must match the original train split")
        if not rows.positive.eq(rows[source_column].map(train.positive)).all():
            raise ValueError("Exported labels differ from the original train split")
        if "copy_index" in rows:
            self.rows = self._order_copies(rows, train.index)
        elif source_column == "source_image_id":
            self.rows = self._order_pairs(rows, train.index)
        else:
            self.rows = rows.set_index("ImageId").loc[train.index]
        self.images = self._resolve_files("image_path")
        self.masks = self._resolve_files("mask_path") if task == "segmentation" else None
        self.surfaces = None
        if task == "regression":
            surfaces = self.rows.surface_pct.astype(float)
            if not surfaces.between(0, 100).all():
                raise ValueError("Invalid surface_pct values in the exported manifest")
            if not (surfaces.gt(0) == self.rows.positive.eq("True")).all():
                raise ValueError("surface_pct disagrees with the exported labels")
            self.surfaces = surfaces.to_numpy(dtype=np.float32)

    def _resolve_files(self, column: str) -> list[Path]:
        files = [(self.root / path).resolve() for path in self.rows[column]]
        if len(set(files)) != len(files) or any(
            not path.is_relative_to(self.root) or not path.is_file() for path in files
        ):
            raise ValueError(f"{column} must contain unique files inside the dataset")
        return files

    @staticmethod
    def _order_pairs(rows: pd.DataFrame, source_ids: pd.Index) -> pd.DataFrame:
        if "variant" not in rows:
            raise ValueError("Paired exported manifests must name each variant")
        keys = ["source_image_id", "variant"]
        expected = pd.MultiIndex.from_product(
            [source_ids, ["clahe", "clahe_rotation"]], names=keys
        )
        pairs = rows.set_index(keys)
        if not pairs.index.is_unique or set(pairs.index) != set(expected):
            raise ValueError("Expected one CLAHE image and one rotated CLAHE image per train source")
        return pairs.loc[expected].set_index("ImageId")

    @staticmethod
    def _order_copies(rows: pd.DataFrame, source_ids: pd.Index) -> pd.DataFrame:
        """Order an enlarged train set: each original followed by its copies."""
        rows = rows.assign(copy_index=rows.copy_index.astype(int))
        keys = ["source_image_id", "copy_index"]
        if rows.duplicated(keys).any() or rows.copy_index.eq(0).sum() != len(source_ids):
            raise ValueError("Expected exactly one original per train source")
        position = rows.source_image_id.map({name: i for i, name in enumerate(source_ids)})
        return rows.assign(_position=position).sort_values(["_position", "copy_index"]).drop(
            columns="_position").set_index("ImageId")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        with Image.open(self.images[index]) as image:
            if image.mode != "L":
                raise ValueError(f"Expected a grayscale PNG: {self.images[index]}")
            pixels = np.asarray(image, dtype=np.float32) / 255.0
        positive = self.rows.positive.iloc[index] == "True"
        if self.surfaces is not None:
            target = torch.tensor(self.surfaces[index], dtype=torch.float32)
        elif self.masks is None:
            target = torch.tensor(float(positive))
        else:
            with Image.open(self.masks[index]) as image:
                mask = np.asarray(image)
            foreground = mask == 255
            if mask.shape != pixels.shape or ((mask != 0) & ~foreground).any() or bool(foreground.any()) != positive:
                raise ValueError(f"Invalid binary mask or label mismatch: {self.masks[index]}")
            target = torch.from_numpy(resize(foreground, self.size, mask=True)[None, ...]).float()
        return {
            "ImageId": self.rows.index[index],
            "image": torch.from_numpy(resize(pixels, self.size)[None, ...]),
            "target": target,
            "original_shape": torch.tensor(pixels.shape, dtype=torch.int64),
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
    augmentation: dict[str, object] | None = None,
    train_manifest: Path | None = None,
) -> DataLoader:
    if train_manifest is None:
        dataset = PulmoDataset(
            split, task, paths=paths, size=size, augment=augment, augmentation=augmentation
        )
    else:
        if split != "train" or augment or augmentation:
            raise ValueError("An exported manifest requires the train split without augmentation")
        dataset = ExportedVisionTrain(train_manifest.resolve(), paths, size, task)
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
