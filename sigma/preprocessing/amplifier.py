"""Residual amplifier (Phase 1.5): BatchNorm content-whitening + learnable gain.

Motivation (measured, not assumed). The fixed SRM/Bayar suppressor produces a
noise residual whose magnitude is dominated by image *content*: on raw [0,255]
BOSSBase crops the per-channel content std is ~18, while the S-UNIWARD 0.4bpp
stego perturbation contributes std ~0.27 — an SNR of ~1.5%. Fed directly into a
global backbone + global statistical pooling, that ~1e-4 relative signal sits
below the optimiser's noise floor and the classifier never leaves 50% (this was
the real cause of the "stuck at chance" runs, not the AMP/NaN first suspected).

Two ingredients fix it, both standard in spatial-domain steganalysis CNNs
(SRNet, Ye-Net, Zhu-Net) and both previously absent from SIGMA+:

* **BatchNorm** standardises each residual channel across the batch, so image
  content (the bulk of the distribution) is whitened and the network operates on
  a comparable scale regardless of the input intensity range.
* A shallow **trainable residual conv stack** learns to amplify the
  embedding-correlated component of the residual into dedicated channels, so that
  by the time the statistical pooling head reads per-channel moments, the stego
  evidence is a first-order effect rather than a 1e-4 perturbation.

This block is deliberately shallow (a few 3x3 convs) and resolution-preserving
(no downsampling): it is a *conditioning* front-end for the Mamba backbone, not a
replacement for it. Ablate it with ``model.amplifier.enabled: false`` to recover
the original suppressor->backbone path.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock(nn.Module):
    """Pre-activation-free residual conv block: x + BN(Conv(ReLU(BN(Conv(x)))))."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = self.bn2(self.conv2(y))
        return F.relu(x + y, inplace=True)


class ResidualAmplifier(nn.Module):
    """BN-whitened, resolution-preserving residual amplifier.

    Parameters
    ----------
    in_channels:
        Channels of the suppressor output (SRM + Bayar streams).
    channels:
        Width of the amplified residual feature map (fed to the backbone stem).
    depth:
        Number of residual conv blocks after the input projection.
    """

    def __init__(self, in_channels: int, channels: int = 32, depth: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = channels
        self.input_norm = nn.BatchNorm2d(in_channels)          # whiten the raw residual
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[_ResBlock(channels) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.proj(self.input_norm(x)))

    def extra_repr(self) -> str:
        return f"in_channels={self.in_channels}, out_channels={self.out_channels}"
