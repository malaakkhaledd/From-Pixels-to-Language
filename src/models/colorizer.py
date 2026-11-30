"""ResNet-50 encoder-decoder for grayscale-to-RGB bird colorization."""
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.models.registry import build_encoder


class ConvBlock(nn.Module):
    """Two small convolutions that refine one decoder stage."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = min(8, out_channels)
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class UpBlock(nn.Module):
    """Upsample decoder features, join a matching encoder map, then refine."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.refine = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(torch.cat((x, skip), dim=1))


class BirdColorizer(nn.Module):
    """Predict an RGB image in [0, 1] from an ImageNet-normalized gray input."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        if not hasattr(encoder, "forward_spatial"):
            raise TypeError("BirdColorizer needs a ResNet encoder with forward_spatial().")
        self.encoder = encoder
        self.up3 = UpBlock(2048, 1024, 256)
        self.up2 = UpBlock(256, 512, 128)
        self.up1 = UpBlock(128, 256, 64)
        self.up_stem = UpBlock(64, 64, 32)
        self.output = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        input_size = x.shape[-2:]
        stem, layer1, layer2, layer3, layer4 = self.encoder.forward_spatial(x)
        y = self.up3(layer4, layer3)
        y = self.up2(y, layer2)
        y = self.up1(y, layer1)
        y = self.up_stem(y, stem)
        y = F.interpolate(y, size=input_size, mode="bilinear", align_corners=False)
        return self.output(y)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and getattr(self.encoder, "frozen", False):
            # Keep the frozen ResNet's batch-normalization statistics fixed.
            self.encoder.eval()
        return self


def build_colorizer(checkpoint_path: str | Path, freeze_encoder: bool = True) -> BirdColorizer:
    """Build the colorizer and initialize its ResNet-50 from the M1 checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    encoder = build_encoder("resnet50", pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_state = checkpoint.get("model_state", {})
    encoder_state = {
        key.removeprefix("encoder."): value
        for key, value in model_state.items()
        if key.startswith("encoder.")
    }
    if not encoder_state:
        raise ValueError(f"No encoder weights found in checkpoint: {checkpoint_path}")
    encoder.load_state_dict(encoder_state, strict=True)

    if freeze_encoder:
        for parameter in encoder.parameters():
            parameter.requires_grad = False
        encoder.frozen = True
    return BirdColorizer(encoder)
