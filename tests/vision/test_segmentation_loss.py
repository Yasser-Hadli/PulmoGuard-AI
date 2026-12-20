import pytest
import torch
import torch.nn.functional as F

from src.vision.pipelines.train_segmentation import segmentation_loss


def batch():
    masks = torch.zeros(2, 1, 8, 8)
    masks[0, :, 2:6, 2:6] = 1  # one positive radiograph, one healthy
    logits = torch.randn(2, 1, 8, 8, generator=torch.Generator().manual_seed(0))
    return logits, masks


def per_image_dice(logits, masks):
    p, y = logits.sigmoid().flatten(1), masks.flatten(1)
    return (2 * (p * y).sum(1) + 1) / (p.sum(1) + y.sum(1) + 1)


def test_default_loss_is_unchanged() -> None:
    logits, masks = batch()
    expected = F.binary_cross_entropy_with_logits(logits, masks) + 1 - per_image_dice(logits, masks).mean()
    assert torch.isclose(segmentation_loss(logits, masks), expected)
    assert torch.isclose(segmentation_loss(logits, masks, dice_on="all"), expected)


def test_positive_dice_ignores_healthy_radiographs() -> None:
    logits, masks = batch()
    expected = F.binary_cross_entropy_with_logits(logits, masks) + 1 - per_image_dice(logits, masks)[0]
    assert torch.isclose(segmentation_loss(logits, masks, dice_on="positives"), expected)


def test_empty_prediction_on_healthy_batch_is_not_rewarded_by_dice() -> None:
    logits, masks = torch.full((2, 1, 8, 8), -10.0), torch.zeros(2, 1, 8, 8)
    loss = segmentation_loss(logits, masks, dice_on="positives")
    assert torch.isclose(loss, F.binary_cross_entropy_with_logits(logits, masks))


def test_predicting_nothing_is_penalised_on_positive_radiographs() -> None:
    _, masks = batch()
    nothing = torch.full((2, 1, 8, 8), -10.0)
    # The BCE part is identical in both modes. With dice_on="all" the healthy image
    # adds a perfect Dice that halves the penalty of the missed positive; with
    # "positives" the empty prediction costs about one full Dice point.
    gap = segmentation_loss(nothing, masks, dice_on="positives") - segmentation_loss(nothing, masks, dice_on="all")
    assert 0.45 < float(gap) < 0.5


def test_unknown_mode_is_rejected() -> None:
    logits, masks = batch()
    with pytest.raises(ValueError):
        segmentation_loss(logits, masks, dice_on="negatives")
