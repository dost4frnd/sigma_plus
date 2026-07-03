"""Training losses.

The task is binary (cover vs. stego) with a single logit, so binary
cross-entropy with logits is the natural objective (numerically stabler than
sigmoid + BCE). We add an optional label-smoothing variant, which can reduce
overconfidence and is cheap to try in an ablation; it is off by default so the
default run matches the paper's stated BCE objective.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEWithLogitsLoss(nn.Module):
    """Thin wrapper so the loss is selected by config like everything else."""

    def __init__(self, pos_weight: float | None = None):
        super().__init__()
        self.pos_weight = None if pos_weight is None else torch.tensor(float(pos_weight))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pw = self.pos_weight.to(logits.device) if self.pos_weight is not None else None
        return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)


class SmoothBCEWithLogitsLoss(nn.Module):
    """BCE with symmetric label smoothing: targets 1->1-eps, 0->eps."""

    def __init__(self, smoothing: float = 0.05):
        super().__init__()
        if not 0.0 <= smoothing < 0.5:
            raise ValueError("smoothing must be in [0, 0.5)")
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return F.binary_cross_entropy_with_logits(logits, target)


def pair_loss(cover_logits: torch.Tensor, stego_logits: torch.Tensor,
              anchor_weight: float = 0.3) -> torch.Tensor:
    """Pair-constraint objective for matched (cover, stego) crops.

    The dominant term is a *pairwise* ranking loss ``-log sigmoid(s_stego -
    s_cover)``: because the two inputs are the same crop differing only by the
    embedding, the shared image content cancels in the gradient, isolating the
    steganographic signal (the reason plain unpaired BCE cannot leave 50% on
    subtle payloads). A small absolute-BCE anchor keeps the logits centred so the
    fixed 0-threshold used at inference remains calibrated.

    ``cover_logits`` / ``stego_logits`` are ``(P,)`` or ``(P, 1)`` tensors of the
    matched cover / stego logits in a batch of ``P`` pairs.
    """
    sc = cover_logits.reshape(-1)
    ss = stego_logits.reshape(-1)
    ranking = F.softplus(-(ss - sc)).mean()
    anchor = 0.5 * (F.binary_cross_entropy_with_logits(sc, torch.zeros_like(sc))
                    + F.binary_cross_entropy_with_logits(ss, torch.ones_like(ss)))
    return ranking + anchor_weight * anchor


def build_loss(name: str = "bce", **kwargs) -> nn.Module:
    name = name.lower()
    if name in ("bce", "bcewithlogits"):
        return BCEWithLogitsLoss(pos_weight=kwargs.get("pos_weight"))
    if name in ("smooth_bce", "label_smoothing"):
        return SmoothBCEWithLogitsLoss(smoothing=kwargs.get("smoothing", 0.05))
    raise ValueError(f"Unknown loss '{name}'")
