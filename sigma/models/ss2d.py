"""2-D Selective Scan (SS2D) with genuine four-direction traversal.

The original prototype flattened the feature map in a single raster order and
scanned it forward and backward with one shared 1-D Mamba. That is *bidirectional
along one ordering* (closer to Vim), not the four-direction cross-scan the paper
claimed. Following VMamba (Liu et al., 2024), true SS2D unfolds the map along
four trajectories:

    1. horizontal, top-left -> bottom-right (row-major)
    2. horizontal, reversed (bottom-right -> top-left)
    3. vertical,   top-left -> bottom-right (column-major)
    4. vertical,   reversed

each is scanned by a 1-D selective SSM, then the four outputs are mapped back to
image order and merged (summed). This module implements that cross-scan /
cross-merge explicitly.

Weight sharing
--------------
``share_weights=True`` (default, matching VMamba's reference design) uses one
SSM instance for all four directions, which keeps the parameter count low. Set it
to ``False`` to give each direction its own SSM (more capacity, more parameters).
This is now an explicit, logged choice rather than an implicit artifact.

``directions=2`` reproduces the original two-direction behaviour for the ablation
study (horizontal forward+backward only).
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from .ssm_backend import build_ssm


def _to_seq(x: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> (B, H*W, C) in row-major order."""
    b, c, h, w = x.shape
    return x.flatten(2).transpose(1, 2)


def _to_img(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """(B, H*W, C) row-major -> (B, C, H, W)."""
    b, n, c = x.shape
    return x.transpose(1, 2).view(b, c, h, w)


class SS2D(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 directions: int = 4, share_weights: bool = True,
                 force_fallback: bool = False):
        super().__init__()
        if directions not in (2, 4):
            raise ValueError("directions must be 2 or 4")
        self.directions = directions
        self.share_weights = share_weights
        self.d_model = d_model

        n_ssm = 1 if share_weights else directions
        self.ssms = nn.ModuleList([
            build_ssm(d_model, d_state=d_state, d_conv=d_conv, expand=expand,
                      force_fallback=force_fallback)
            for _ in range(n_ssm)
        ])

    def _ssm(self, idx: int) -> nn.Module:
        return self.ssms[0] if self.share_weights else self.ssms[idx]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        outputs: List[torch.Tensor] = []

        # --- Direction 1 & 2: horizontal (row-major) forward + reverse ---
        seq_h = _to_seq(x)                                   # (B, HW, C)
        out1 = self._ssm(0)(seq_h)
        outputs.append(_to_img(out1, h, w))

        rev = torch.flip(seq_h, dims=[1])
        out2 = torch.flip(self._ssm(1 % len(self.ssms))(rev), dims=[1])
        outputs.append(_to_img(out2, h, w))

        if self.directions == 4:
            # --- Direction 3 & 4: vertical (column-major) forward + reverse ---
            x_t = x.transpose(2, 3).contiguous()             # swap H,W -> column-major seq
            seq_v = _to_seq(x_t)                             # (B, WH, C)
            out3 = self._ssm(2 % len(self.ssms))(seq_v)
            out3_img = _to_img(out3, w, h).transpose(2, 3)   # back to (B,C,H,W)
            outputs.append(out3_img)

            rev_v = torch.flip(seq_v, dims=[1])
            out4 = torch.flip(self._ssm(3 % len(self.ssms))(rev_v), dims=[1])
            out4_img = _to_img(out4, w, h).transpose(2, 3)
            outputs.append(out4_img)

        # Cross-merge: sum the direction maps.
        merged = torch.stack(outputs, dim=0).sum(dim=0)
        return merged

    def extra_repr(self) -> str:
        return (f"d_model={self.d_model}, directions={self.directions}, "
                f"share_weights={self.share_weights}")
