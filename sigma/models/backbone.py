"""Global Sequence Modeler (Phase 2): VSS blocks + multi-scale backbone.

Changes from the prototype:

* Normalisation is ``LayerNorm`` over channels (VMamba's design) applied in
  token form, instead of ``BatchNorm2d`` inside the block. BatchNorm couples
  samples in a batch and behaves differently at the small batch sizes typical of
  high-resolution steganalysis; LayerNorm is the more standard choice for
  SSM/transformer blocks and removes that confound. (This was a flagged reviewer
  concern; the choice is now explicit.)
* Each VSS block is residual: ``x = x + SS2D(LN(x))`` then ``x = x + MLP(LN(x))``,
  a standard pre-norm residual design that stabilises optimisation.
* The backbone stores the feature map *before* each downsample, and does not
  perform a redundant downsample after the last stage.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from .ss2d import SS2D


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channel dim of a (B, C, H, W) tensor."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B,C,H,W) -> (B,H,W,C) -> norm -> back
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2).contiguous()


class VSSBlock(nn.Module):
    """Pre-norm residual visual state-space block."""

    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 directions: int = 4, share_weights: bool = True, mlp_ratio: float = 2.0,
                 drop: float = 0.0, force_fallback: bool = False):
        super().__init__()
        self.norm1 = ChannelLayerNorm(dim)
        self.ss2d = SS2D(dim, d_state=d_state, d_conv=d_conv, expand=expand,
                         directions=directions, share_weights=share_weights,
                         force_fallback=force_fallback)
        self.norm2 = ChannelLayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden, kernel_size=1),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv2d(hidden, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ss2d(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MambaBackbone(nn.Module):
    """Multi-scale backbone producing one feature map per stage.

    Parameters
    ----------
    in_channels:
        Channels of the suppressed noise tensor (e.g. 34 for 30 SRM + 4 Bayar).
    dim:
        Base embedding dimension after the stem projection.
    num_stages:
        Number of stages; a downsample halves H,W between consecutive stages.
    widen:
        If ``True``, channel width doubles at each downsample (pyramid), matching
        typical hierarchical vision backbones; if ``False`` width stays constant
        (the prototype's behaviour). The pooling head reads ``stage_dims`` so both
        are supported transparently.
    """

    def __init__(self, in_channels: int, dim: int = 64, num_stages: int = 4,
                 d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 directions: int = 4, share_weights: bool = True, widen: bool = False,
                 drop: float = 0.0, force_fallback: bool = False):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, dim, kernel_size=3, padding=1)

        self.blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.stage_dims: List[int] = []

        cur = dim
        for stage in range(num_stages):
            self.stage_dims.append(cur)
            self.blocks.append(VSSBlock(
                cur, d_state=d_state, d_conv=d_conv, expand=expand,
                directions=directions, share_weights=share_weights, drop=drop,
                force_fallback=force_fallback,
            ))
            if stage < num_stages - 1:
                nxt = cur * 2 if widen else cur
                # Downsample: strided conv (also changes width when widening).
                self.downsamples.append(nn.Conv2d(cur, nxt, kernel_size=2, stride=2))
                cur = nxt

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.stem(x)
        features: List[torch.Tensor] = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            features.append(x)
            if i < len(self.downsamples):
                x = self.downsamples[i](x)
        return features
