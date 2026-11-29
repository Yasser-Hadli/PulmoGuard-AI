import numpy as np
import pytest

from src.vision.verification_masques import decode_rle, merge_masks


def test_negative_rle_is_an_empty_binary_mask():
    mask = decode_rle("-1", (4, 5))
    assert mask.shape == (4, 5)
    assert mask.dtype == np.uint8
    assert int(mask.sum()) == 0


def test_relative_rle_and_union_are_decoded():
    first = decode_rle("1 2 1 1", (2, 3))
    merged = merge_masks(["1 2", "3 1"], (2, 3))
    assert int(first.sum()) == 3
    assert int(merged.sum()) == 3
    assert set(np.unique(merged)) <= {0, 1}


@pytest.mark.parametrize("value", ["", "1", "a 2", "-2 3", "1 0", "99 2"])
def test_invalid_rle_is_rejected(value):
    with pytest.raises(ValueError):
        decode_rle(value, (4, 4))
