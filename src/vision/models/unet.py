"""Lightweight two-dimensional U-Net for grayscale radiographs."""

import torch
from torch import nn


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
