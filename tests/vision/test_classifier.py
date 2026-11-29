import torch

from src.vision.models import PneumothoraxClassifier


def test_classifier_accepts_grayscale_batches():
    model = PneumothoraxClassifier(pretrained=False, input_strategy="single_channel")
    model.eval()
    with torch.no_grad():
        logits = model(torch.zeros(2, 1, 64, 64))
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()


def test_repeat_strategy_keeps_three_channel_backbone():
    model = PneumothoraxClassifier(pretrained=False, input_strategy="repeat")
    assert model.backbone.conv1.in_channels == 3
