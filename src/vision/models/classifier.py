"""Binary pneumothorax classifier based on a ResNet backbone."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class PneumothoraxClassifier(nn.Module):
    """ResNet18 with a single binary logit output.

    The default `single_channel` strategy changes the first convolution from
    three RGB channels to one grayscale channel. With pretrained weights, the
    RGB kernels are averaged so that their learned edge/texture filters remain
    usable. The alternative `repeat` strategy keeps the original convolution
    and repeats grayscale pixels three times in `forward`.
    """

    def __init__(
        self,
        *,
        pretrained: bool = True,
        input_strategy: str = "single_channel",
        dropout: float = 0.2,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        if input_strategy not in {"single_channel", "repeat"}:
            raise ValueError("input_strategy must be 'single_channel' or 'repeat'")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.input_strategy = input_strategy
        if input_strategy == "single_channel":
            original = self.backbone.conv1
            replacement = nn.Conv2d(
                1,
                original.out_channels,
                kernel_size=original.kernel_size,
                stride=original.stride,
                padding=original.padding,
                bias=False,
            )
            with torch.no_grad():
                replacement.weight.copy_(original.weight.mean(dim=1, keepdim=True))
            self.backbone.conv1 = replacement

        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, 1))
        self._backbone_frozen = False
        self.set_backbone_trainable(not freeze_backbone)

    @property
    def backbone_frozen(self) -> bool:
        return self._backbone_frozen

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze feature extraction while keeping the head trainable."""
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad = trainable or name.startswith("fc.")
        self._backbone_frozen = not trainable

    def train(self, mode: bool = True) -> "PneumothoraxClassifier":
        super().train(mode)
        if mode and self._backbone_frozen:
            for module in self.backbone.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError("Expected grayscale input shaped [batch, 1, height, width]")
        if self.input_strategy == "repeat":
            images = images.repeat(1, 3, 1, 1)
        return self.backbone(images).squeeze(1)


def build_classifier(
    model_name: str,
    *,
    pretrained: bool,
    input_strategy: str,
    dropout: float,
    freeze_backbone: bool,
) -> PneumothoraxClassifier:
    if model_name != "resnet18":
        raise ValueError(f"Unsupported classification model: {model_name}")
    return PneumothoraxClassifier(
        pretrained=pretrained,
        input_strategy=input_strategy,
        dropout=dropout,
        freeze_backbone=freeze_backbone,
    )
