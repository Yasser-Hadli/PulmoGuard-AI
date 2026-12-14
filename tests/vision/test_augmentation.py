import torch

from src.vision.data.augmentation import (
    AugmentationSettings,
    augment_image_and_mask,
)


def test_augmentation_preserves_shape_range_and_binary_mask() -> None:
    torch.manual_seed(42)
    image = torch.linspace(0, 1, 64 * 64).reshape(1, 64, 64)
    mask = torch.zeros_like(image)
    mask[:, 20:40, 25:45] = 1
    settings = AugmentationSettings(
        brightness=0.1,
        contrast=0.1,
        rotation_degrees=5,
        translate_fraction=0.03,
        scale_min=0.95,
        scale_max=1.05,
    )
    augmented_image, augmented_mask = augment_image_and_mask(
        image, mask, settings
    )
    assert augmented_image.shape == image.shape
    assert augmented_mask.shape == mask.shape
    assert float(augmented_image.min()) >= 0
    assert float(augmented_image.max()) <= 1
    assert set(torch.unique(augmented_mask).tolist()).issubset({0.0, 1.0})


def test_augmentation_rejects_excessive_rotation() -> None:
    settings = AugmentationSettings(rotation_degrees=20)
    image = torch.zeros(1, 32, 32)
    try:
        augment_image_and_mask(image, image, settings)
    except ValueError as error:
        assert "rotation_degrees" in str(error)
    else:
        raise AssertionError("Invalid augmentation settings were accepted")
