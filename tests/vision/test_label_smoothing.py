from pathlib import Path

import pytest
import torch
from torch import nn

from src.vision.pipelines.train_classification import SmoothedBCEWithLogitsLoss
from src.vision.training.configuration import load_classification_config


def test_smoothing_pulls_targets_toward_one_half() -> None:
    logits = torch.tensor([2.0, -1.0, 0.5])
    targets = torch.tensor([1.0, 0.0, 1.0])
    weight = torch.tensor([1.99])
    smoothed = SmoothedBCEWithLogitsLoss(0.05, pos_weight=weight)(logits, targets)
    expected = nn.BCEWithLogitsLoss(pos_weight=weight)(logits, torch.tensor([0.975, 0.025, 0.975]))
    assert torch.isclose(smoothed, expected)


def test_zero_smoothing_is_the_plain_loss() -> None:
    logits, targets = torch.randn(8), torch.randint(0, 2, (8,)).float()
    assert torch.isclose(SmoothedBCEWithLogitsLoss(0.0)(logits, targets), nn.BCEWithLogitsLoss()(logits, targets))


def test_v8_configuration_is_valid_and_older_configs_have_no_smoothing() -> None:
    v8 = load_classification_config("configs/classification_v8.yaml")
    assert v8.training["label_smoothing"] == 0.05 and v8.model["dropout"] == 0.5
    for path in Path("configs").glob("classification_v[1-7]*.yaml"):
        assert "label_smoothing" not in load_classification_config(path).training


def test_invalid_smoothing_is_rejected(tmp_path) -> None:
    text = Path("configs/classification_v8.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(text.replace("label_smoothing: 0.05", "label_smoothing: 0.6"), encoding="utf-8")
    with pytest.raises(ValueError):
        load_classification_config(bad)
