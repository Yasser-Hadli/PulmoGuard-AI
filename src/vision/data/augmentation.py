"""Configurable, geometry-safe augmentations for chest X-ray tensors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as functional


@dataclass(frozen=True)
class AugmentationSettings:
    """Moderate intensity and geometric perturbations for training only."""

    brightness: float = 0.0
    contrast: float = 0.0
    rotation_degrees: float = 0.0
    translate_fraction: float = 0.0
    scale_min: float = 1.0
    scale_max: float = 1.0

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "AugmentationSettings":
        settings = cls(
            brightness=float(values.get("brightness", 0.0)),
            contrast=float(values.get("contrast", 0.0)),
            rotation_degrees=float(values.get("rotation_degrees", 0.0)),
            translate_fraction=float(values.get("translate_fraction", 0.0)),
            scale_min=float(values.get("scale_min", 1.0)),
            scale_max=float(values.get("scale_max", 1.0)),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if not 0 <= self.brightness <= 0.5:
            raise ValueError("brightness must be in [0, 0.5]")
        if not 0 <= self.contrast <= 0.5:
            raise ValueError("contrast must be in [0, 0.5]")
        if not 0 <= self.rotation_degrees <= 15:
            raise ValueError("rotation_degrees must be in [0, 15]")
        if not 0 <= self.translate_fraction <= 0.1:
            raise ValueError("translate_fraction must be in [0, 0.1]")
        if not 0.8 <= self.scale_min <= self.scale_max <= 1.2:
            raise ValueError("scale range must satisfy 0.8 <= min <= max <= 1.2")


def _uniform(low: float, high: float) -> float:
    return float(low + (high - low) * torch.rand(()))


def augment_image_and_mask(
    image: torch.Tensor,
    mask: torch.Tensor,
    settings: AugmentationSettings,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply shared geometry and image-only intensity augmentation."""
    if image.ndim != 3 or mask.shape != image.shape or image.shape[0] != 1:
        raise ValueError("Expected aligned image and mask shaped [1, height, width]")
    settings.validate()
    angle = _uniform(-settings.rotation_degrees, settings.rotation_degrees)
    max_dx = settings.translate_fraction * image.shape[-1]
    max_dy = settings.translate_fraction * image.shape[-2]
    translate = [round(_uniform(-max_dx, max_dx)), round(_uniform(-max_dy, max_dy))]
    scale = _uniform(settings.scale_min, settings.scale_max)
    image = functional.affine(
        image,
        angle=angle,
        translate=translate,
        scale=scale,
        shear=[0.0, 0.0],
        interpolation=InterpolationMode.BILINEAR,
        fill=0.0,
    )
    mask = functional.affine(
        mask,
        angle=angle,
        translate=translate,
        scale=scale,
        shear=[0.0, 0.0],
        interpolation=InterpolationMode.NEAREST,
        fill=0.0,
    )
    brightness_factor = _uniform(1 - settings.brightness, 1 + settings.brightness)
    contrast_factor = _uniform(1 - settings.contrast, 1 + settings.contrast)
    image = functional.adjust_brightness(image, brightness_factor)
    image = functional.adjust_contrast(image, contrast_factor).clamp(0, 1)
    return image, (mask >= 0.5).float()
