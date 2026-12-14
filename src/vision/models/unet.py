"""Lightweight two-dimensional U-Net for grayscale radiographs."""

import torch
from torch import nn
from torch.nn.functional import interpolate
from torchvision.models import ResNet18_Weights, resnet18


def conv_block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, width: int = 16):
        super().__init__()
        channels = (width, 2 * width, 4 * width, 8 * width)
        self.encoder = nn.ModuleList(conv_block(i, o) for i, o in zip((1, *channels), channels))
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(i, o, 2, stride=2)
            for i, o in zip(channels[:0:-1], channels[-2::-1])
        )
        self.decoder = nn.ModuleList(conv_block(2 * c, c) for c in channels[-2::-1])
        self.output = nn.Conv2d(width, 1, 1)

    def forward(self, image):
        skips = []
        hidden = image
        for block in self.encoder[:-1]:
            hidden = block(hidden)
            skips.append(hidden)
            hidden = self.pool(hidden)
        hidden = self.encoder[-1](hidden)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            hidden = block(torch.cat((up(hidden), skip), dim=1))
        return self.output(hidden)


class ResNetUNet(nn.Module):
    """ResNet18 encoder with skip connections and a full-resolution decoder."""

    def __init__(self, width: int, pretrained: bool):
        super().__init__()
        encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        grayscale = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            grayscale.weight.copy_(encoder.conv1.weight.mean(dim=1, keepdim=True))
        self.stem = nn.Sequential(grayscale, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.encoder = nn.ModuleList((encoder.layer1, encoder.layer2, encoder.layer3, encoder.layer4))
        self.decoding = nn.ModuleList((
            conv_block(512 + 256, 8 * width),
            conv_block(8 * width + 128, 4 * width),
            conv_block(4 * width + 64, 2 * width),
            conv_block(2 * width + 64, width),
        ))
        self.output = nn.Sequential(conv_block(width, width), nn.Conv2d(width, 1, 1))

    def forward(self, image):
        skips = [self.stem(image)]
        hidden = self.pool(skips[0])
        for block in self.encoder:
            hidden = block(hidden)
            skips.append(hidden)
        for block, skip in zip(self.decoding, reversed(skips[:-1])):
            hidden = interpolate(hidden, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            hidden = block(torch.cat((hidden, skip), dim=1))
        hidden = interpolate(hidden, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(hidden)


def build_unet(config, *, initialize: bool = False):
    encoder = config.get("encoder", "plain")
    if encoder == "resnet18":
        return ResNetUNet(config["width"], pretrained=initialize and config.get("pretrained", False))
    if encoder == "plain":
        return UNet(config["width"])
    raise ValueError(f"Unknown segmentation encoder: {encoder}")

from .unet_anas import PneumothoraxUNet, build_segmenter
