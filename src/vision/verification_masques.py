"""Decode and validate SIIM-ACR run-length encoded masks."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def decode_rle(rle: str, shape: tuple[int, int]) -> np.ndarray:
    """Decode SIIM relative RLE in column-major order into a binary mask."""
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("Mask shape must contain two positive dimensions")
    if not isinstance(rle, str) or not rle.strip():
        raise ValueError("RLE annotation is missing")

    value = rle.strip()
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    if value == "-1":
        return flat.reshape(shape, order="F")

    try:
        values = [int(item) for item in value.split()]
    except ValueError as exc:
        raise ValueError("RLE must contain integers") from exc
    if not values or len(values) % 2:
        raise ValueError("RLE must contain offset/length pairs")

    previous_end = 0
    for offset, length in zip(values[::2], values[1::2]):
        if offset < 0 or length <= 0:
            raise ValueError("RLE offset and length must be valid")
        start = previous_end + offset
        end = start + length
        if end > flat.size:
            raise ValueError("RLE exceeds mask boundaries")
        flat[start:end] = 1
        previous_end = end
    return flat.reshape(shape, order="F")


def merge_masks(annotations: Iterable[str], shape: tuple[int, int]) -> np.ndarray:
    """Merge all annotations for one image without double counting overlaps."""
    mask = np.zeros(shape, dtype=np.uint8)
    seen = False
    for annotation in annotations:
        seen = True
        mask |= decode_rle(annotation, shape)
    if not seen:
        raise ValueError("At least one annotation is required")
    return mask


# Compatibility name used by the original Sprint 1 code.
fusionner = merge_masks
