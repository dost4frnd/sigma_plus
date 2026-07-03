"""Noise-residual convolution front-ends: fixed SRM and constrained Bayar.

Two fixes from the review are implemented here:

1. ``SRMConv2d`` loads the *actual* SRM high-pass bank (``srm_filters.py``) as a
   non-trainable buffer, instead of freezing random noise.

2. ``BayarConv2d`` enforces the Bayar constraint by *construction* on every
   forward pass using ordinary autograd-tracked tensor ops. The original
   prototype mutated ``self.weight.data`` in place inside ``forward`` and reset
   the centre tap to ``-1`` by hand. That pattern (a) silently breaks under
   ``torch.compile`` / DDP / AMP because it edits a leaf tensor's storage, and
   (b) discards gradient flow through the projection. Here the free parameter is
   unconstrained; the constrained kernel is a differentiable function of it, so
   the constraint always holds and gradients propagate correctly.

The Bayar constraint (Bayar & Stamm, 2016):
    * the centre tap is fixed to -1,
    * the remaining taps of each filter sum to +1.
This forces the filter to predict the centre pixel from its neighbourhood and
output the prediction residual.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .srm_filters import get_srm_kernels, num_available_kernels


class SRMConv2d(nn.Module):
    """Fixed SRM high-pass convolution.

    Parameters
    ----------
    num_filters:
        Number of SRM kernels to use. Defaults to the full available bank.
    in_channels:
        Number of input channels (1 for grayscale). Each SRM kernel is applied
        independently to every input channel (depthwise-style), so the output has
        ``in_channels * num_filters`` channels. For steganalysis inputs are
        grayscale, so this is just ``num_filters``.
    """

    def __init__(self, num_filters: int | None = None, in_channels: int = 1):
        super().__init__()
        if num_filters is None:
            num_filters = num_available_kernels()
        self.num_filters = num_filters
        self.in_channels = in_channels

        kernels = get_srm_kernels(num_filters)                    # (K, 5, 5)
        weight = torch.from_numpy(np.asarray(kernels, dtype=np.float32))
        weight = weight.unsqueeze(1)                              # (K, 1, 5, 5)
        if in_channels > 1:
            weight = weight.repeat(in_channels, 1, 1, 1)         # (K*Cin, 1, 5, 5)
        # Registered as a buffer => moves with .to(device), saved in state_dict,
        # never receives gradients.
        self.register_buffer("weight", weight)
        self.out_channels = weight.shape[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        groups = self.in_channels if self.in_channels > 1 else 1
        return F.conv2d(x, self.weight, stride=1, padding=2, groups=groups)

    def extra_repr(self) -> str:
        return f"num_filters={self.num_filters}, out_channels={self.out_channels}, fixed=True"


class BayarConv2d(nn.Module):
    """Constrained convolution with the Bayar centre-suppression constraint.

    The constraint is applied differentiably in ``forward`` via a helper that
    zeroes the centre, normalises the remaining taps to sum to 1, then sets the
    centre to -1. No in-place edits of the parameter storage occur.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 4, kernel_size: int = 5,
                 stride: int = 1, padding: int = 2, eps: float = 1e-6):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("Bayar kernel_size must be odd")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.eps = eps

        # Free (unconstrained) parameter. Constraint is imposed at forward time.
        self.raw_weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        nn.init.xavier_uniform_(self.raw_weight)

        # Centre mask as a buffer (1 everywhere except the centre tap).
        centre = kernel_size // 2
        mask = torch.ones(1, 1, kernel_size, kernel_size)
        mask[0, 0, centre, centre] = 0.0
        self.register_buffer("centre_mask", mask)

    def constrained_weight(self) -> torch.Tensor:
        """Return the Bayar-constrained kernel as a differentiable tensor."""
        centre = self.kernel_size // 2
        # Zero out the centre tap of every filter.
        w = self.raw_weight * self.centre_mask
        # Sum of the remaining taps, per (out, in) filter.
        denom = w.sum(dim=(2, 3), keepdim=True)
        # Normalise so neighbours sum to +1 (avoid divide-by-zero).
        w = w / (denom + self.eps)
        # Set centre tap to -1 without in-place editing the leaf parameter:
        # build a one-hot centre tensor and combine.
        centre_onehot = (1.0 - self.centre_mask)          # 1 at centre, 0 elsewhere
        w = w * self.centre_mask + (-1.0) * centre_onehot
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.constrained_weight()
        return F.conv2d(x, w, stride=self.stride, padding=self.padding)

    def extra_repr(self) -> str:
        return (f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
                f"kernel_size={self.kernel_size}, constrained=Bayar")
