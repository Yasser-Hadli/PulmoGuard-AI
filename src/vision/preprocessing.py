"""DICOM reading, normalization, and shared image/mask geometry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from PIL import Image
from pydicom.pixels import apply_modality_lut, apply_voi_lut


def index_dicoms(directory: str | Path) -> dict[str, Path]:
    """Map DICOM stems to paths and reject ambiguous identifiers."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"DICOM directory does not exist: {root}")
    paths: dict[str, Path] = {}
    for path in root.rglob("*.dcm"):
        if path.stem in paths:
            raise ValueError(f"Duplicate DICOM identifier: {path.stem}")
        paths[path.stem] = path
    if not paths:
        raise ValueError(f"No DICOM files found in {root}")
    return paths


def normalize(pixels: np.ndarray) -> np.ndarray:
    """Normalize a finite 2-D array to float32 values in [0, 1]."""
    array = np.asarray(pixels, dtype=np.float64)
    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
        raise ValueError("A finite non-empty 2-D pixel array is required")
    low, high = float(array.min()), float(array.max())
    if high == low:
        return np.zeros(array.shape, dtype=np.float32)
    return ((array - low) / (high - low)).astype(np.float32)


def read_dicom(path: str | Path) -> tuple[np.ndarray, tuple[int, int]]:
    """Read one monochrome DICOM and return normalized pixels and shape."""
    try:
        dataset = pydicom.dcmread(path)
        pixels = dataset.pixel_array
        expected_shape = (int(dataset.Rows), int(dataset.Columns))
        if pixels.ndim != 2 or pixels.shape != expected_shape:
            raise ValueError("DICOM pixel dimensions do not match metadata")
        interpretation = str(dataset.PhotometricInterpretation)
        if interpretation not in {"MONOCHROME1", "MONOCHROME2"}:
            raise ValueError(f"Unsupported photometric interpretation: {interpretation}")
        transformed = apply_voi_lut(apply_modality_lut(pixels, dataset), dataset)
        result = normalize(transformed)
        if interpretation == "MONOCHROME1" and np.ptp(result) > 0:
            result = 1.0 - result
        return result.astype(np.float32, copy=False), expected_shape
    except Exception as exc:
        raise ValueError(f"Unable to read DICOM {path}: {type(exc).__name__}: {exc}") from exc


def resize(array: np.ndarray, size: int | tuple[int, int] = 256, *, mask: bool = False) -> np.ndarray:
    """Resize with aspect-ratio preservation and centered zero padding."""
    source = np.asarray(array)
    if source.ndim != 2 or not source.size or not np.isfinite(source).all():
        raise ValueError("A finite non-empty 2-D array is required")
    if mask and not np.isin(source, (0, 1)).all():
        raise ValueError("Masks must be binary")

    target_h, target_w = (size, size) if isinstance(size, int) else size
    if min(source.shape[0], source.shape[1], target_h, target_w) <= 0:
        raise ValueError("Image dimensions must be positive")
    scale = min(target_h / source.shape[0], target_w / source.shape[1])
    resized_h = max(1, round(source.shape[0] * scale))
    resized_w = max(1, round(source.shape[1] * scale))
    interpolation = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
    dtype = np.uint8 if mask else np.float32
    resized = np.asarray(
        Image.fromarray(source.astype(dtype)).resize((resized_w, resized_h), interpolation)
    )
    output = np.zeros((target_h, target_w), dtype=dtype)
    top = (target_h - resized_h) // 2
    left = (target_w - resized_w) // 2
    output[top : top + resized_h, left : left + resized_w] = resized
    return output
