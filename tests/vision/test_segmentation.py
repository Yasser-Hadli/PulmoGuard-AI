from pathlib import Path

import pytest
import torch

from src.vision.models import PneumothoraxUNet, build_segmenter
from src.vision.pipelines.export_segmentation_masks import select_indices
from src.vision.training.configuration import load_segmentation_config
from src.vision.training.segmentation import (
    DiceBCELoss,
    SegmentationMeter,
    surface_percent,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BIG = 20.0  # logit far from the decision boundary


def masks_to_logits(mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask > 0, torch.tensor(BIG), torch.tensor(-BIG))


def test_unet_outputs_one_logit_per_pixel():
    model = PneumothoraxUNet(pretrained=False)
    model.eval()
    with torch.no_grad():
        logits = model(torch.zeros(2, 1, 64, 64))
    assert logits.shape == (2, 1, 64, 64)
    assert torch.isfinite(logits).all()


def test_unet_repeat_strategy_and_builder():
    model = build_segmenter("unet_resnet18", pretrained=False, input_strategy="repeat")
    assert model.stem[0].in_channels == 3
    with pytest.raises(ValueError):
        build_segmenter("unknown", pretrained=False, input_strategy="single_channel")


def test_unet_rejects_invalid_inputs():
    model = PneumothoraxUNet(pretrained=False)
    with pytest.raises(ValueError):
        model(torch.zeros(1, 3, 64, 64))
    with pytest.raises(ValueError):
        model(torch.zeros(1, 1, 50, 64))


def test_meter_perfect_prediction_and_empty_negative():
    targets = torch.zeros(2, 1, 8, 8)
    targets[0, 0, 2:4, 2:4] = 1  # positive image, 4 pixels; second image negative
    meter = SegmentationMeter()
    meter.update(masks_to_logits(targets), targets)
    metrics = meter.compute()
    assert metrics["dice"] == pytest.approx(1.0)
    assert metrics["iou"] == pytest.approx(1.0)
    assert metrics["dice_positive"] == pytest.approx(1.0)
    assert metrics["negative_empty_rate"] == pytest.approx(1.0)
    assert metrics["positive_detected_rate"] == pytest.approx(1.0)
    assert metrics["surface_mae"] == pytest.approx(0.0)
    assert metrics["positive_images"] == 1


def test_meter_partial_overlap_and_false_positive():
    targets = torch.zeros(2, 1, 8, 8)
    targets[0, 0, 0, 0:4] = 1  # 4 true pixels
    predictions = torch.zeros(2, 1, 8, 8)
    predictions[0, 0, 0, 2:6] = 1  # 4 predicted, 2 shared
    predictions[1, 0, 7, 7] = 1  # false positive on the negative image
    meter = SegmentationMeter()
    meter.update(masks_to_logits(predictions), targets)
    metrics = meter.compute()
    assert metrics["dice_positive"] == pytest.approx(2 * 2 / (4 + 4))
    assert metrics["iou_positive"] == pytest.approx(2 / 6)
    assert metrics["negative_empty_rate"] == pytest.approx(0.0)
    assert metrics["dice"] == pytest.approx((0.5 + 0.0) / 2)


def test_meter_rejects_empty_epoch():
    with pytest.raises(ValueError):
        SegmentationMeter().compute()


def test_surface_percent():
    mask = torch.zeros(10, 10)
    mask[:2, :5] = 1
    assert surface_percent(mask) == pytest.approx(10.0)


def test_loss_is_lower_for_better_predictions():
    targets = torch.zeros(1, 1, 8, 8)
    targets[0, 0, 2:6, 2:6] = 1
    criterion = DiceBCELoss(dice_weight=0.5)
    good = criterion(masks_to_logits(targets), targets)
    bad = criterion(masks_to_logits(1 - targets), targets)
    assert good < bad
    assert good < 0.05


def test_unet_can_overfit_a_tiny_batch():
    torch.manual_seed(0)
    model = PneumothoraxUNet(pretrained=False)
    images = torch.rand(2, 1, 64, 64)
    targets = torch.zeros(2, 1, 64, 64)
    targets[0, 0, 16:40, 10:30] = 1
    criterion = DiceBCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    first = None
    for _ in range(15):
        optimizer.zero_grad()
        loss = criterion(model(images), targets)
        loss.backward()
        optimizer.step()
        first = loss.item() if first is None else first
    assert loss.item() < first


def test_select_indices_balances_positive_and_negative():
    labels = [False, True, False, True, True, False]
    assert select_indices(labels, positives=2, negatives=1) == [1, 3, 0]


def test_segmentation_config_is_valid():
    config = load_segmentation_config(PROJECT_ROOT / "configs" / "segmentation.yaml")
    assert config.model["name"] == "unet_resnet18"
    assert int(config.data["image_size"]) % 32 == 0


def test_segmentation_config_rejects_bad_image_size(tmp_path):
    text = (PROJECT_ROOT / "configs" / "segmentation.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(text.replace("image_size: 256", "image_size: 250"), encoding="utf-8")
    with pytest.raises(ValueError):
        load_segmentation_config(bad)
