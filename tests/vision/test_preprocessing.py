import numpy as np
import pytest

from src.vision.preprocessing import normalize, resize


def test_normalization_maps_pixels_to_unit_interval():
    result = normalize(np.array([[10, 20], [30, 40]], dtype=np.int16))
    assert result.dtype == np.float32
    assert result.min() == pytest.approx(0.0)
    assert result.max() == pytest.approx(1.0)


def test_constant_image_becomes_zero_without_nan():
    result = normalize(np.full((3, 3), 7))
    assert np.isfinite(result).all()
    assert not result.any()


def test_non_finite_pixels_are_rejected():
    with pytest.raises(ValueError):
        normalize(np.array([[0.0, np.nan]]))


def test_mask_resize_remains_binary_and_preserves_target_shape():
    mask = np.zeros((4, 8), dtype=np.uint8)
    mask[:, 2:4] = 1
    result = resize(mask, (10, 10), mask=True)
    assert result.shape == (10, 10)
    assert set(np.unique(result)) <= {0, 1}
