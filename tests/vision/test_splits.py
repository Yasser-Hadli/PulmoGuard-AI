from pathlib import Path

import pandas as pd

from src.vision.split_dataset import build_splits


def _annotation_rows(count: int = 40) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ImageId": [f"image-{index:03d}" for index in range(count)],
            "EncodedPixels": ["1 2" if index % 2 else "-1" for index in range(count)],
        }
    )


def test_splits_are_disjoint_complete_and_reproducible(tmp_path: Path):
    annotations = tmp_path / "train-rle.csv"
    _annotation_rows().to_csv(annotations, index=False)
    first = build_splits(annotations, tmp_path / "first", random_state=42)
    second = build_splits(annotations, tmp_path / "second", random_state=42)

    all_ids = [set(frame.ImageId) for frame in first.values()]
    assert len(set.union(*all_ids)) == 40
    assert not (all_ids[0] & all_ids[1])
    assert not (all_ids[0] & all_ids[2])
    assert not (all_ids[1] & all_ids[2])
    for name in first:
        assert set(first[name].ImageId) == set(second[name].ImageId)
        assert 0.35 <= float(first[name].positive.mean()) <= 0.65
