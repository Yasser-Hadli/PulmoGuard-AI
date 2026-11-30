"""U-Net for pneumothorax segmentation with a ResNet18 encoder.

The encoder reuses the torchvision ResNet18 architecture (optionally with
ImageNet weights). It is independent from the team's classification
checkpoint: the three vision models are trained and evaluated separately.

Feature map sizes for a 256x256 input:

    stem    64 x 128 x 128   (conv1 + bn + relu)
    layer1  64 x  64 x  64
    layer2 128 x  32 x  32
    layer3 256 x  16 x  16
    layer4 512 x   8 x   8   (bottleneck)

The decoder upsamples step by step and concatenates the encoder feature map of
the same resolution (skip connection) so that fine borders are preserved.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def _conv_bn_relu(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class DecoderBlock(nn.Module):
    """Upsample x2, concatenate the skip connection, then two 3x3 convolutions."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            _conv_bn_relu(in_channels + skip_channels, out_channels),
            _conv_bn_relu(out_channels, out_channels),
        )

    def forward(self, features: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:
        features = F.interpolate(features, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            features = torch.cat([features, skip], dim=1)
        return self.convs(features)


class PneumothoraxUNet(nn.Module):
    """U-Net returning one logit per pixel, shaped [batch, 1, height, width]."""

    def __init__(
        self,
        *,
        pretrained: bool = True,
        input_strategy: str = "single_channel",
        decoder_channels: tuple[int, int, int, int, int] = (256, 128, 64, 64, 32),
    ) -> None:
        super().__init__()
        if input_strategy not in {"single_channel", "repeat"}:
            raise ValueError("input_strategy must be 'single_channel' or 'repeat'")
        if len(decoder_channels) != 5 or min(decoder_channels) <= 0:
            raise ValueError("decoder_channels must contain five positive integers")

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        self.input_strategy = input_strategy
        if input_strategy == "single_channel":
            # Same adaptation as the classifier: average the RGB kernels so the
            # pretrained edge/texture filters remain usable on grayscale X-rays.
            original = backbone.conv1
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
            backbone.conv1 = replacement

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        c1, c2, c3, c4, c5 = decoder_channels
        self.decoder4 = DecoderBlock(512, 256, c1)  # 1/32 -> 1/16
        self.decoder3 = DecoderBlock(c1, 128, c2)  # 1/16 -> 1/8
        self.decoder2 = DecoderBlock(c2, 64, c3)  # 1/8  -> 1/4
        self.decoder1 = DecoderBlock(c3, 64, c4)  # 1/4  -> 1/2
        self.decoder0 = DecoderBlock(c4, 0, c5)  # 1/2  -> 1/1
        self.head = nn.Conv2d(c5, 1, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError("Expected grayscale input shaped [batch, 1, height, width]")
        if images.shape[-2] % 32 or images.shape[-1] % 32:
            raise ValueError("Height and width must be multiples of 32")
        if self.input_strategy == "repeat":
            images = images.repeat(1, 3, 1, 1)

        stem = self.stem(images)
        e1 = self.layer1(self.pool(stem))
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)

        d = self.decoder4(e4, e3)
        d = self.decoder3(d, e2)
        d = self.decoder2(d, e1)
        d = self.decoder1(d, stem)
        d = self.decoder0(d, None)
        return self.head(d)


def build_segmenter(
    model_name: str,
    *,
    pretrained: bool,
    input_strategy: str,
) -> PneumothoraxUNet:
    if model_name != "unet_resnet18":
        raise ValueError(f"Unsupported segmentation model: {model_name}")
    return PneumothoraxUNet(pretrained=pretrained, input_strategy=input_strategy)
