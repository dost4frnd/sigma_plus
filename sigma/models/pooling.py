"""Pooling heads (Phase 3): GAP baseline, GSP moment heads, adaptive fusion.

Fixes and additions from the review:

* Moment convention is now consistent and matches Algorithm 1 in the paper:
  all moments use the *population* (N-denominator) estimator. The prototype mixed
  torch's unbiased ``.var()`` (N-1) with a biased manual skew/kurtosis numerator.
* Kurtosis is reported as *excess* kurtosis (subtract 3) so a Gaussian maps to 0,
  which is the interpretable convention for the explainability figures.
* "Adaptive statistical fusion" is implemented as a genuine learned gating
  mechanism, not the plain ``torch.cat`` the prototype used. A small
  squeeze-and-excitation-style network produces per-(scale, moment, channel)
  weights so the model can learn how much to trust variance vs. skewness vs.
  kurtosis at each scale.

Every head takes a list of multi-scale feature maps (one per backbone stage) and
returns a 1-D descriptor ``(B, out_dim)``. Each head exposes ``out_dim(dims)``
so the classifier input size is computed programmatically (no hand-maintained
magic numbers).
"""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn


def _flatten_spatial(f: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> (B, C, H*W)."""
    return f.view(f.size(0), f.size(1), -1)


def _population_moments(f_flat: torch.Tensor, eps: float, which: Sequence[str]) -> List[torch.Tensor]:
    """Compute requested population moments over the spatial dimension.

    ``which`` is any subset/order of {"var", "skew", "kurt"}.
    Returns a list of (B, C) tensors in the requested order.

    The moments are always computed in float32. Under AMP/autocast the backbone
    features are float16, and the higher-order terms overflow that range: a
    residual activation of O(1e2) taken to the fourth power (kurtosis) is O(1e8),
    far above float16's max (~6.5e4), which yields inf/NaN and destroys training.
    Casting to float32 here keeps the fp32-conditioned descriptor while leaving
    the rest of the network in mixed precision.
    """
    f_flat = f_flat.float()
    mean = f_flat.mean(dim=2, keepdim=True)
    centered = f_flat - mean
    var = (centered ** 2).mean(dim=2)                       # population variance (N)
    std = torch.sqrt(var + eps)

    out: List[torch.Tensor] = []
    for name in which:
        if name == "var":
            out.append(var)
        elif name == "skew":
            m3 = (centered ** 3).mean(dim=2)
            out.append(m3 / (std ** 3 + eps))
        elif name == "kurt":
            m4 = (centered ** 4).mean(dim=2)
            out.append(m4 / (std ** 4 + eps) - 3.0)         # excess kurtosis
        else:  # pragma: no cover - guarded by config validation
            raise ValueError(f"Unknown moment '{name}'")
    return out


def _power_normalize(x: torch.Tensor) -> torch.Tensor:
    """Signed square-root power normalization: y = sign(x) * sqrt(|x|).

    Standard in second-order/bilinear pooling (Lin et al., 2015; improved Fisher
    vectors). Compresses the heavy dynamic range of higher-order moments
    (variance and especially kurtosis, which involves 4th powers) so a linear
    classifier sees a well-conditioned descriptor. Without it, raw [0,255]-scale
    inputs make kurtosis explode and the logits diverge.
    """
    return torch.sign(x) * torch.sqrt(torch.abs(x) + 1e-12)


class GAPHead(nn.Module):
    """Baseline Global Average Pooling (first-order mean only)."""

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        return torch.cat([_flatten_spatial(f).mean(dim=2) for f in features], dim=1)

    @staticmethod
    def out_dim(dims: Sequence[int]) -> int:
        return sum(dims)                                     # 1 value per channel


class GSPHead(nn.Module):
    """Global Statistical Pooling over a configurable set of higher-order moments.

    ``moments`` selects which of variance/skewness/kurtosis to concatenate.
    Fusion is plain concatenation (the paper's default GSP); use
    ``AdaptiveGSPHead`` for learned fusion. ``power_norm`` applies signed-sqrt
    normalisation to each moment for scale stability (on by default).

    ``include_mean`` prepends the per-channel first-order mean (the GAP feature)
    to the descriptor. Empirically the mean of the (BN-whitened, rectified)
    backbone features carries the strongest per-example steganographic evidence;
    the higher-order moments add to it rather than replace it. With
    ``include_mean=False`` this reproduces the mean-free GSP head used for the
    ablations. The mean is *not* power-normalised (it is already O(1) after the
    descriptor LayerNorm); only the higher-order moments are.
    """

    def __init__(self, moments: Sequence[str] = ("var", "skew", "kurt"), eps: float = 1e-5,
                 power_norm: bool = True, include_mean: bool = False):
        super().__init__()
        self.moments = tuple(moments)
        self.eps = eps
        self.power_norm = power_norm
        self.include_mean = include_mean

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        per_scale = []
        for f in features:
            f_flat = _flatten_spatial(f)
            parts = []
            if self.include_mean:
                parts.append(f_flat.float().mean(dim=2))      # (B, C) first-order mean
            ms = _population_moments(f_flat, self.eps, self.moments)
            moment_desc = torch.cat(ms, dim=1)                # (B, C * n_moments)
            if self.power_norm:
                moment_desc = _power_normalize(moment_desc)
            parts.append(moment_desc)
            per_scale.append(torch.cat(parts, dim=1))
        return torch.cat(per_scale, dim=1)

    def out_dim(self, dims: Sequence[int]) -> int:
        per_channel = len(self.moments) + (1 if self.include_mean else 0)
        return sum(dims) * per_channel


class AdaptiveGSPHead(nn.Module):
    """GSP with learned per-channel gating across moments (adaptive fusion).

    For each scale we stack the moment vectors into a (B, n_moments, C) tensor and
    learn a gating weight in [0, 1] for every (moment, channel) via a tiny MLP on
    the concatenated moment statistics (squeeze-and-excitation style). The gated
    moments are then concatenated. The output dimensionality is identical to the
    plain GSP head, so the classifier size is unchanged — only the emphasis is
    learned.
    """

    def __init__(self, dims: Sequence[int], moments: Sequence[str] = ("var", "skew", "kurt"),
                 eps: float = 1e-5, reduction: int = 4, power_norm: bool = True,
                 include_mean: bool = False):
        super().__init__()
        self.moments = tuple(moments)
        self.eps = eps
        self.n_moments = len(self.moments)
        self.power_norm = power_norm
        self.include_mean = include_mean

        # One gating network per scale (channel counts differ per scale).
        self.gates = nn.ModuleList()
        for c in dims:
            hidden = max(4, (c * self.n_moments) // reduction)
            self.gates.append(nn.Sequential(
                nn.Linear(c * self.n_moments, hidden),
                nn.GELU(),
                nn.Linear(hidden, c * self.n_moments),
                nn.Sigmoid(),
            ))

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        outputs = []
        for scale_idx, f in enumerate(features):
            f_flat = _flatten_spatial(f)
            ms = _population_moments(f_flat, self.eps, self.moments)   # list of (B, C)
            stacked = torch.cat(ms, dim=1)                            # (B, C*n_moments)
            if self.power_norm:
                stacked = _power_normalize(stacked)
            gate = self.gates[scale_idx](stacked)                    # (B, C*n_moments) in [0,1]
            gated = stacked * gate
            # The first-order mean is passed through ungated (it is the strongest,
            # most reliable term); the gate learns how much to trust the moments.
            outputs.append(torch.cat([f_flat.float().mean(dim=2), gated], dim=1)
                           if self.include_mean else gated)
        return torch.cat(outputs, dim=1)

    def out_dim(self, dims: Sequence[int]) -> int:
        return sum(dims) * (self.n_moments + (1 if self.include_mean else 0))


def build_pool(kind: str, dims: Sequence[int], eps: float = 1e-5):
    """Factory mapping a config string to a pooling head.

    kinds: ``gap``, ``gsp_var``, ``gsp_var_skew``, ``gsp_full``, ``gsp_adaptive``,
    and the mean-augmented variants ``gsp_full_mean`` / ``gsp_adaptive_mean``
    (higher-order moments concatenated with the first-order GAP mean). The
    mean-free variants are retained for the pooling ablation.
    """
    kind = kind.lower()
    if kind == "gap":
        return GAPHead()
    if kind == "gsp_var":
        return GSPHead(moments=("var",), eps=eps)
    if kind == "gsp_var_skew":
        return GSPHead(moments=("var", "skew"), eps=eps)
    if kind == "gsp_full":
        return GSPHead(moments=("var", "skew", "kurt"), eps=eps)
    if kind == "gsp_full_mean":
        return GSPHead(moments=("var", "skew", "kurt"), eps=eps, include_mean=True)
    if kind == "gsp_adaptive":
        return AdaptiveGSPHead(dims=dims, moments=("var", "skew", "kurt"), eps=eps)
    if kind == "gsp_adaptive_mean":
        return AdaptiveGSPHead(dims=dims, moments=("var", "skew", "kurt"), eps=eps, include_mean=True)
    raise ValueError(f"Unknown pooling kind '{kind}'")
