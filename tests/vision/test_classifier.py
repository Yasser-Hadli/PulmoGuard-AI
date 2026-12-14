import torch
from torch import nn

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


def test_backbone_can_be_frozen_then_unfrozen():
    model = PneumothoraxClassifier(pretrained=False, freeze_backbone=True)
    assert model.backbone_frozen
    assert all(
        parameter.requires_grad
        for name, parameter in model.backbone.named_parameters()
        if name.startswith("fc.")
    )
    assert all(
        not parameter.requires_grad
        for name, parameter in model.backbone.named_parameters()
        if not name.startswith("fc.")
    )
    model.train()
    assert all(
        not module.training
        for module in model.backbone.modules()
        if isinstance(module, nn.BatchNorm2d)
    )
    model.set_backbone_trainable(True)
    assert not model.backbone_frozen
    assert all(parameter.requires_grad for parameter in model.parameters())
