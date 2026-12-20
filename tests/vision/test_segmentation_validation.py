import torch

from src.vision.pipelines.train_segmentation import segmentation_loss, validate


class Constant(torch.nn.Module):
    """Predict the same logit map for every image."""

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.logits = logits

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.logits.expand(len(images), -1, -1, -1)


def batch(target: torch.Tensor) -> dict:
    return {"image": torch.zeros(len(target), 1, 8, 8), "target": target, "ImageId": [str(i) for i in range(len(target))]}


def test_validation_reports_the_training_loss_without_changing_metrics() -> None:
    target = torch.zeros(2, 1, 8, 8)
    target[0, :, 2:6, 2:6] = 1
    logits = torch.full((1, 1, 8, 8), -3.0)
    logits[..., 2:6, 2:6] = 3.0
    report, _ = validate(Constant(logits), [batch(target)], torch.device("cpu"), size=8)
    # The constant model also paints the negative image: one false alarm.
    assert report["dice_positive"] == 1.0 and report["false_positive_masks"] == 1
    expected = segmentation_loss(logits.expand(2, -1, -1, -1), target)
    assert abs(report["val_loss"] - float(expected)) < 1e-6


def test_validation_loss_is_computed_on_the_evaluation_grid() -> None:
    target = torch.zeros(1, 1, 16, 16)
    target[..., 4:12, 4:12] = 1
    logits = torch.full((1, 1, 8, 8), -3.0)
    logits[..., 2:6, 2:6] = 3.0
    report, _ = validate(Constant(logits), [batch(target)], torch.device("cpu"), size=8)
    assert report["val_loss"] > 0 and report["dice_positive"] > 0.9
