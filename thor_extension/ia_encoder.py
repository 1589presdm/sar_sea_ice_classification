import torch
from torch import nn
from terratorch.registry import TERRATORCH_BACKBONE_REGISTRY


@TERRATORCH_BACKBONE_REGISTRY.register
class IAEncoder(nn.Module):
    """small CNN encoder for the Sentinel-1 IA channel."""

    def __init__(
        self,
        in_channels: int = 1,
        channels: tuple[int, int, int] = (8, 16, 32),
        **kwargs,
    ):
        super().__init__()

        c1, c2, c3 = channels

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1),
            nn.GELU(),

            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),

            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

        self.out_channels = [c3]

    def forward(self, x: torch.Tensor):
        if x.ndim != 4:
            raise ValueError(
                f"Expected input with shape [B, C, H, W], got {x.shape}"
            )

        if x.shape[1] != 1:
            raise ValueError(
                f"IAEncoder expects one IA channel, got {x.shape[1]}"
            )

        x = self.encoder(x)

        return [x]