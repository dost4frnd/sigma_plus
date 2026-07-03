"""Noise-Assisted Semantic Suppressor (Phase 1).

Concatenates a fixed SRM stream and a trainable constrained-Bayar stream to
produce a noise-residual tensor with semantic content suppressed. Note (from the
review): this SRM+Bayar recipe is standard forensic preprocessing also used by
ForMa; the novelty of SIGMA+ is not this block but the statistical pooling head
and the localization->classification reformulation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .bayar_conv import BayarConv2d, SRMConv2d


class SemanticSuppressor(nn.Module):
    def __init__(self, in_channels: int = 1, num_srm: int | None = None, num_bayar: int = 4,
                 use_srm: bool = True, use_bayar: bool = True):
        super().__init__()
        if not (use_srm or use_bayar):
            raise ValueError("SemanticSuppressor needs at least one of SRM/Bayar enabled")
        self.use_srm = use_srm
        self.use_bayar = use_bayar

        out = 0
        if use_srm:
            self.srm = SRMConv2d(num_filters=num_srm, in_channels=in_channels)
            out += self.srm.out_channels
        if use_bayar:
            self.bayar = BayarConv2d(in_channels=in_channels, out_channels=num_bayar)
            out += num_bayar
        self.out_channels = out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        streams = []
        if self.use_srm:
            streams.append(self.srm(x))
        if self.use_bayar:
            streams.append(self.bayar(x))
        return torch.cat(streams, dim=1) if len(streams) > 1 else streams[0]
