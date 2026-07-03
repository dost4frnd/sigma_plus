"""Spatial Rich Model (SRM) high-pass filter bank.

The original prototype initialised its "SRM" convolution with
``nn.init.normal_(mean=0, std=0.5)`` and then froze it. Freezing random noise
does not make it SRM; it is just 30 fixed random high-pass-ish kernels. This
module provides an explicit, well-documented bank of high-pass residual kernels
derived from the classic SRM design of Fridrich & Kodovsky (TIFS 2012).

Design notes
------------
* The canonical SRM uses 30 basic linear filters of varying support (up to 5x5).
  We express every kernel on a common 5x5 grid (smaller kernels are zero-padded
  and centred) so they can live in a single ``Conv2d`` weight of shape
  ``(K, 1, 5, 5)``. This is standard practice in CNN steganalysis front-ends
  (e.g. Ye et al., Yedroudj-Net).
* Each kernel is a *high-pass* residual operator: its taps sum to zero, so it
  suppresses smooth content and keeps the high-frequency component where the
  stego signal lives.
* Kernels are normalised by their per-filter L1 norm so their output magnitudes
  are comparable; this only rescales and does not change the zero-sum property.
* These are FIXED (``requires_grad = False``). This is a deliberate inductive
  bias: it guarantees the front-end always extracts a genuine noise residual
  rather than drifting toward content features during training.

The bank here is a representative, reproducible subset of the SRM family
(first/second/third-order differences, the classic KV kernel, edge and square
kernels, and their rotations). It is intentionally transparent and easy to audit
rather than an opaque copy of a specific reference file. If you want the full
30-filter minmax set, drop the coefficients into ``_RAW_KERNELS`` below; the rest
of the pipeline adapts automatically to ``num_srm_filters``.
"""

from __future__ import annotations

from typing import List

import numpy as np


def _pad_to_5x5(kernel: np.ndarray) -> np.ndarray:
    """Centre a smaller (odd) kernel inside a 5x5 grid, zero-padded."""
    k = np.asarray(kernel, dtype=np.float32)
    assert k.shape[0] == k.shape[1] and k.shape[0] % 2 == 1 and k.shape[0] <= 5
    out = np.zeros((5, 5), dtype=np.float32)
    off = (5 - k.shape[0]) // 2
    out[off:off + k.shape[0], off:off + k.shape[1]] = k
    return out


# --- Base residual kernels (before rotation / normalisation) -----------------
# First-order horizontal difference (1x2 expressed on 3x3 grid).
_FIRST = np.array([[0, 0, 0],
                   [0, -1, 1],
                   [0, 0, 0]], dtype=np.float32)

# Second-order (SPAM-like) horizontal.
_SECOND = np.array([[0, 0, 0],
                    [1, -2, 1],
                    [0, 0, 0]], dtype=np.float32)

# Third-order horizontal.
_THIRD = np.array([[0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0],
                   [1, -3, 3, -1, 0],
                   [0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0]], dtype=np.float32)

# Classic KV 5x5 kernel (the well-known SRM square filter).
_KV = np.array([[-1, 2, -2, 2, -1],
                [2, -6, 8, -6, 2],
                [-2, 8, -12, 8, -2],
                [2, -6, 8, -6, 2],
                [-1, 2, -2, 2, -1]], dtype=np.float32) / 12.0

# "EDGE" 3x3 (first-order edge, non-symmetric).
_EDGE3 = np.array([[0, 0, 0],
                   [-1, 2, -1],
                   [0, 0, 0]], dtype=np.float32)

# 3x3 second-order "square" (Laplacian-like, zero sum).
_SQUARE3 = np.array([[-1, 2, -1],
                     [2, -4, 2],
                     [-1, 2, -1]], dtype=np.float32) / 4.0

# 3x3 diagonal second-order.
_DIAG = np.array([[1, 0, -1],
                  [0, 0, 0],
                  [-1, 0, 1]], dtype=np.float32)


def _rotations(kernel: np.ndarray) -> List[np.ndarray]:
    """Return the 4 axis-aligned rotations of a kernel (0/90/180/270 deg)."""
    out = []
    k = kernel.copy()
    for _ in range(4):
        out.append(k.copy())
        k = np.rot90(k)
    return out


def _build_bank() -> np.ndarray:
    """Assemble the SRM bank as an array of shape (K, 5, 5)."""
    kernels: List[np.ndarray] = []

    # Directional first/second/third order + their rotations.
    for base in (_FIRST, _SECOND, _EDGE3, _DIAG):
        for rot in _rotations(base):
            kernels.append(_pad_to_5x5(rot))
    for rot in _rotations(_THIRD):                # third-order + rotations (5x5)
        kernels.append(rot.astype(np.float32))

    # Symmetric square kernels (no rotation needed, but include once each).
    kernels.append(_KV)
    kernels.append(_pad_to_5x5(_SQUARE3))

    bank = np.stack(kernels, axis=0).astype(np.float32)

    # Enforce exact zero-sum (guards against float drift) and L1-normalise.
    for i in range(bank.shape[0]):
        bank[i] -= bank[i].mean()             # force taps to sum to ~0
        l1 = np.abs(bank[i]).sum()
        if l1 > 0:
            bank[i] /= l1
    return bank


# Cache the assembled bank at import time.
_BANK = _build_bank()


def get_srm_kernels(num_filters: int | None = None) -> np.ndarray:
    """Return the SRM kernel bank as a float32 array of shape ``(K, 5, 5)``.

    Parameters
    ----------
    num_filters:
        If given, the bank is truncated (or, if fewer are available, tiled with
        additional rotations) to exactly this many filters. Defaults to the full
        assembled bank.
    """
    bank = _BANK
    if num_filters is None:
        return bank.copy()
    if num_filters <= bank.shape[0]:
        return bank[:num_filters].copy()
    # Repeat with 90-degree rotations to reach the requested count.
    extra = []
    i = 0
    while bank.shape[0] + len(extra) < num_filters:
        extra.append(np.rot90(bank[i % bank.shape[0]]).copy())
        i += 1
    return np.concatenate([bank, np.stack(extra, 0)], 0)[:num_filters].astype(np.float32)


def num_available_kernels() -> int:
    return _BANK.shape[0]
