"""Model definitions and checkpoint utilities for LULC semantic segmentation."""

from pathlib import Path
from typing import Optional, Union

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv-BatchNorm-ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """Custom 3-stage 7.71M-parameter U-Net with dimension-safe skip concatenation."""

    def __init__(self, in_channels: int = 3, out_channels: int = 8) -> None:
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        features = [64, 128, 256]
        ch = in_channels
        for feature in features:
            self.downs.append(DoubleConv(ch, feature))
            ch = feature

        for feature in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feature * 2, feature))

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip_connections = []
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx // 2]
            if x.shape[2:] != skip_connection.shape[2:]:
                x = F.interpolate(
                    x,
                    size=skip_connection.shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )
            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx + 1](concat_skip)

        return self.final_conv(x)


def build_model(
    arch: str = "resnet50_unet",
    num_classes: int = 8,
    in_channels: int = 3,
    encoder_weights: Optional[str] = None,
) -> nn.Module:
    """Instantiates either the 7.71M Custom U-Net or 32.58M ResNet-50 SMP U-Net."""
    if arch == "custom_unet":
        return UNet(in_channels=in_channels, out_channels=num_classes)
    if arch == "resnet50_unet":
        return smp.Unet(
            encoder_name="resnet50",
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
        )
    raise ValueError(f"Unsupported architecture '{arch}'. Choose 'custom_unet' or 'resnet50_unet'.")


def load_checkpoint(
    model: nn.Module,
    weights_path: Union[str, Path],
    device: torch.device,
) -> nn.Module:
    """Safely loads PyTorch weights (`weights_only=True`) and strips DataParallel `module.` prefixes."""
    state = torch.load(weights_path, map_location=device, weights_only=True)
    state_dict = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    clean_state_dict = {
        k.removeprefix("module."): v for k, v in state_dict.items()
    }
    model.load_state_dict(clean_state_dict, strict=True)
    return model
