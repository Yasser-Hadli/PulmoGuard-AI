from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.vision.data.augmentation import AugmentationSettings
from src.vision.data.dataloaders import ExportedVisionTrain
from src.vision.pipelines.export_augmented_dataset import (
    build_variants,
    change_geometry,
    check_manifest_totals,
    count_images,
    load_settings,
    select_rows,
)

CONFIG_PATH = Path("configs/augmentation_v7.yaml")
SETTINGS = AugmentationSettings(
    brightness=0.15, contrast=0.15, rotation_degrees=7, translate_fraction=0.05,
    scale_min=0.9, scale_max=1.1,
)


def sample(left=60, top=40, size=256):
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[top:top + 70, left:left + 40] = 1
    return mask * 200, mask


def variants(image, mask, copies=20, seed=(42, 0)):
    return list(build_variants(image, mask, copies=copies, seed=seed, settings=SETTINGS))


def test_geometry_moves_image_and_mask_together() -> None:
    image, mask = sample()
    for number in range(50):
        moved, target, _ = change_geometry(image, mask, np.random.default_rng(number), SETTINGS)
        bright = moved > 100
        overlap = 2 * np.count_nonzero(bright & (target == 1)) / (bright.sum() + target.sum())
        assert overlap > 0.97


def test_geometry_values_stay_in_configured_ranges() -> None:
    image, mask = sample()
    for _, _, _, values in variants(image, mask, copies=200)[1:]:
        assert abs(values["rotation_degrees"]) <= 7
        assert 0.9 <= values["zoom_factor"] <= 1.1
        assert abs(values["shift_x"]) <= 0.05 * 256 and abs(values["shift_y"]) <= 0.05 * 256
        assert 0.85 <= values["brightness_factor"] <= 1.15
        assert 0.85 <= values["contrast_factor"] <= 1.15


def test_masks_stay_binary_and_original_is_kept() -> None:
    image, mask = sample()
    result = variants(image, mask)
    assert len(result) == 21
    assert np.array_equal(result[0][1], image) and np.array_equal(result[0][2], mask)
    assert result[0][3]["rotation_degrees"] == 0 and result[0][3]["brightness_factor"] == 1
    for _, pixels, target, _ in result:
        assert pixels.dtype == np.uint8 and set(np.unique(target)) == {0, 1}


def test_mask_touching_the_border_loses_at_most_two_percent() -> None:
    image, mask = sample(left=0, top=0)
    result = variants(image, mask, copies=100)
    for _, _, target, values in result[1:]:
        assert values["mask_outside_pct"] <= 2.0
        # Rotation keeps the area, zoom scales it: what stays inside is >= 98 %.
        assert target.sum() >= 0.97 * mask.sum() * values["zoom_factor"] ** 2
    assert any(values["geometry_draws"] > 1 for *_, values in result[1:])


def test_impossible_geometry_raises_instead_of_shrinking_the_range() -> None:
    image = np.zeros((64, 64), dtype=np.uint8)
    mask = np.ones((64, 64), dtype=np.uint8)
    # A full-frame mask zoomed in by at least 10 % always loses more than 2 %.
    zoom_in = AugmentationSettings(rotation_degrees=7, scale_min=1.1, scale_max=1.2)
    with pytest.raises(ValueError):
        change_geometry(image, mask, np.random.default_rng(0), zoom_in, max_draws=5)


def test_negative_stays_empty_and_copies_are_reproducible() -> None:
    image, _ = sample()
    empty = np.zeros_like(image)
    first, second = variants(image, empty), variants(image, empty)
    assert not any(target.any() for _, _, target, _ in first)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(first, second))
    assert not np.array_equal(first[1][1], first[2][1])
    other = variants(image, empty, seed=(42, 1))
    assert not np.array_equal(first[1][1], other[1][1])


TRAIN_LABELS = [True] * 1665 + [False] * 5807


def test_project_configuration_gives_the_planned_totals() -> None:
    config = load_settings(CONFIG_PATH)
    assert count_images(TRAIN_LABELS, config["copies"]) == {
        "positive": 11655, "negative": 23228, "total": 34883}
    expected = check_manifest_totals(TRAIN_LABELS, config)
    assert expected["manifest_v7a.csv"] == {"positive": 6660, "negative": 23228, "total": 29888}
    assert expected["manifest_v7b.csv"] == {"positive": 11655, "negative": 23228, "total": 34883}


def test_v7a_and_v7b_share_the_first_copies() -> None:
    config = load_settings(CONFIG_PATH)
    manifest = pd.DataFrame(
        [{"ImageId": f"{name}_{i}", "positive": str(positive), "copy_index": str(i)}
         for name, positive, copies in (("p", True, 6), ("n", False, 3)) for i in range(copies + 1)])
    v7a = select_rows(manifest, config["manifests"]["manifest_v7a.csv"])
    v7b = select_rows(manifest, config["manifests"]["manifest_v7b.csv"])
    assert list(v7a.ImageId) == ["p_0", "p_1", "p_2", "p_3", "n_0", "n_1", "n_2", "n_3"]
    assert len(v7b) == 11 and set(v7a.ImageId) <= set(v7b.ImageId)
    assert set(v7b.ImageId) - set(v7a.ImageId) == {"p_4", "p_5", "p_6"}


def test_first_copies_do_not_depend_on_how_many_are_generated() -> None:
    image, mask = sample()
    three, six = variants(image, mask, copies=3), variants(image, mask, copies=6)
    assert all(np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]) for a, b in zip(three, six))


def test_wrong_total_or_clahe_is_rejected(tmp_path) -> None:
    config = load_settings(CONFIG_PATH)
    with pytest.raises(ValueError):
        check_manifest_totals([True] * 10 + [False] * 10, config)
    bad = tmp_path / "bad.yaml"
    bad.write_text(CONFIG_PATH.read_text(encoding="utf-8") + "clahe: {probability: 0.3}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_settings(bad)


def test_loader_orders_copies_and_rejects_missing_original() -> None:
    rows = pd.DataFrame({
        "ImageId": ["b_1", "a_0", "b_0", "a_1"], "source_image_id": ["b", "a", "b", "a"],
        "copy_index": ["1", "0", "0", "1"],
    })
    ordered = ExportedVisionTrain._order_copies(rows, pd.Index(["b", "a"]))
    assert list(ordered.index) == ["b_0", "b_1", "a_0", "a_1"]
    with pytest.raises(ValueError):
        ExportedVisionTrain._order_copies(rows[rows.ImageId != "a_0"], pd.Index(["b", "a"]))
