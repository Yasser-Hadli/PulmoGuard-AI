"""Filesystem configuration for the vision pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class VisionPaths:
    """Resolve external dataset inputs and generated local artifacts."""

    dataset_dir: Path
    dicom_dir: Path
    annotations_csv: Path
    artifacts_dir: Path
    splits_dir: Path

    @classmethod
    def from_env(cls) -> "VisionPaths":
        dataset_dir = Path(
            os.getenv("VISION_DATASET_DIR", PROJECT_ROOT / "data" / "vision")
        ).expanduser()
        dicom_dir = Path(
            os.getenv("VISION_DICOM_DIR", dataset_dir / "dicom-images-train")
        ).expanduser()
        annotations_csv = Path(
            os.getenv("VISION_ANNOTATIONS_CSV", dataset_dir / "train-rle.csv")
        ).expanduser()
        artifacts_dir = Path(
            os.getenv("VISION_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts" / "vision")
        ).expanduser()
        return cls(
            dataset_dir=dataset_dir,
            dicom_dir=dicom_dir,
            annotations_csv=annotations_csv,
            artifacts_dir=artifacts_dir,
            splits_dir=artifacts_dir / "splits",
        )

    def require_inputs(self) -> None:
        missing = [
            path
            for path in (self.dicom_dir, self.annotations_csv)
            if not path.exists()
        ]
        if missing:
            formatted = ", ".join(str(path) for path in missing)
            raise FileNotFoundError(
                f"Vision dataset inputs are missing: {formatted}. "
                "Set VISION_DATASET_DIR or the specific path variables."
            )
