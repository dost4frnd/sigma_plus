"""1-D selective state-space backend.

The reference implementation uses the fused CUDA ``mamba_ssm.Mamba`` kernel,
which requires a CUDA GPU and the ``mamba-ssm`` + ``causal-conv1d`` packages.
That kernel does not exist on CPU-only machines and cannot be compiled in every
environment.

To make the whole pipeline *runnable and testable anywhere* (CPU smoke tests,
CI, laptops without CUDA), we provide a pure-PyTorch selective-scan fallback that
implements the same S6 recurrence

    h_t = exp(dt_t * A) * h_{t-1} + (dt_t * B_t) * x_t
    y_t = C_t . h_t + D * x_t

with input-dependent (selective) ``B_t``, ``C_t`` and ``dt_t``. The fallback is
mathematically faithful but uses a Python-level sequential scan, so it is *slow*
— it exists for correctness and testing, not speed. On the user's GPU the fast
fused kernel is used automatically.

``build_ssm(...)`` returns whichever backend is available; callers do not need to
know which one they got. Both expose ``forward(x)`` for ``x`` of shape
``(B, L, D)`` and return the same shape.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # pragma: no cover - depends on environment
    from mamba_ssm import Mamba as _MambaCUDA
    _HAS_MAMBA = True
except Exception:  # ImportError or CUDA/build errors
    _MambaCUDA = None
    _HAS_MAMBA = False


def mamba_available() -> bool:
    return _HAS_MAMBA


class SelectiveScanFallback(nn.Module):
    """Pure-PyTorch selective SSM (S6) with the same public interface as Mamba.

    Parameters mirror the essential ``mamba_ssm.Mamba`` arguments so configs are
    portable between the two backends.
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = int(expand * d_model)

        # Input projection to (x, z) gate branches, like Mamba.
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        # Depthwise causal conv over the sequence dimension.
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1, bias=True)
        # Projections that make B, C and dt input-dependent (the "selective" part).
        self.x_proj = nn.Linear(self.d_inner, d_state + d_state + 1, bias=False)
        self.dt_proj = nn.Linear(1, self.d_inner, bias=True)

        # State transition A (negative real, log-parameterised for stability) and skip D.
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))          # (d_inner, d_state)
        self.D = nn.Parameter(torch.ones(self.d_inner))  # (d_inner,)

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Sensible dt bias init so initial dt is O(0.1) rather than tiny/huge.
        with torch.no_grad():
            dt_init = math.log(0.1)
            self.dt_proj.bias.fill_(dt_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        B_, L, _ = x.shape
        xz = self.in_proj(x)                              # (B, L, 2*d_inner)
        x_in, z = xz.chunk(2, dim=-1)                     # each (B, L, d_inner)

        # Causal depthwise conv over sequence.
        x_conv = x_in.transpose(1, 2)                     # (B, d_inner, L)
        x_conv = self.conv1d(x_conv)[..., :L]             # trim padding -> causal
        x_conv = x_conv.transpose(1, 2)                   # (B, L, d_inner)
        x_conv = F.silu(x_conv)

        # Input-dependent parameters.
        proj = self.x_proj(x_conv)                        # (B, L, 2*d_state + 1)
        B_mat, C_mat, dt = torch.split(proj, [self.d_state, self.d_state, 1], dim=-1)
        dt = F.softplus(self.dt_proj(dt))                 # (B, L, d_inner), > 0

        A = -torch.exp(self.A_log)                        # (d_inner, d_state), negative

        # Discretise: dA = exp(dt * A). Shapes broadcast to (B, L, d_inner, d_state).
        dt_ = dt.unsqueeze(-1)                            # (B, L, d_inner, 1)
        dA = torch.exp(dt_ * A)                           # (B, L, d_inner, d_state)
        # dB * x: B_mat is (B, L, d_state); broadcast over d_inner.
        dBx = dt_ * B_mat.unsqueeze(2) * x_conv.unsqueeze(-1)  # (B, L, d_inner, d_state)

        # Sequential scan over L (slow but correct).
        h = torch.zeros(B_, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            h = dA[:, t] * h + dBx[:, t]                  # (B, d_inner, d_state)
            y_t = torch.einsum("bdn,bn->bd", h, C_mat[:, t])  # (B, d_inner)
            ys.append(y_t)
        y = torch.stack(ys, dim=1)                        # (B, L, d_inner)
        y = y + x_conv * self.D                           # skip connection

        y = y * F.silu(z)                                 # gate
        return self.out_proj(y)                           # (B, L, D)


def build_ssm(d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
              force_fallback: bool = False) -> nn.Module:
    """Return the best available 1-D selective SSM module.

    Uses the fused CUDA ``mamba_ssm.Mamba`` if importable and not overridden;
    otherwise returns the pure-PyTorch fallback.
    """
    if _HAS_MAMBA and not force_fallback:
        return _MambaCUDA(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    return SelectiveScanFallback(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
