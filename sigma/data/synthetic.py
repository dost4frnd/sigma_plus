"""Synthetic cover/stego data for smoke testing.

Generates a small in-memory dataset that mimics the *statistical* structure the
model keys on: "cover" images are smooth content plus mild Gaussian sensor noise;
"stego" images are the matched cover plus a sparse, zero-mean +-1 perturbation
concentrated in high-frequency (textured) regions — the same kind of signal that
content-adaptive embedding produces.

This is ONLY for verifying the pipeline runs end-to-end. Any metric computed on
this data is a plumbing check, not a scientific result, and must never appear in
the paper. The generator is seeded for determinism.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from .dataset import TensorPairDataset


def _smooth_content(rng: np.random.Generator, size: int) -> np.ndarray:
    """Low-frequency content via upsampled random field, cropped to exact size."""
    coarse = max(2, size // 8)
    small = rng.normal(0, 1, size=(coarse, coarse)).astype(np.float32)
    reps = int(np.ceil(size / coarse))
    up = np.kron(small, np.ones((reps, reps), dtype=np.float32))[:size, :size]
    # normalise to a plausible 0..255 range
    up = (up - up.min()) / (np.ptp(up) + 1e-6) * 200 + 20
    return up


def _texture_mask(content: np.ndarray) -> np.ndarray:
    """High local-variance regions where adaptive embedding would hide."""
    gx = np.abs(np.diff(content, axis=1, prepend=content[:, :1]))
    gy = np.abs(np.diff(content, axis=0, prepend=content[:1, :]))
    grad = gx + gy
    thr = np.quantile(grad, 0.7)
    return (grad > thr).astype(np.float32)


def make_synthetic_dataset(
    n_pairs: int = 40,
    size: int = 32,
    payload: float = 0.4,
    seed: int = 0,
) -> Tuple[TensorPairDataset, list]:
    """Return an in-memory dataset of 2*n_pairs samples and their identities.

    Each pair shares a base-image identity (so leakage-safe splitting can be
    exercised): ``img{k}`` produces one cover and one stego sample.
    """
    rng = np.random.default_rng(seed)
    images = []
    labels = []
    identities = []

    for k in range(n_pairs):
        content = _smooth_content(rng, size)
        sensor = rng.normal(0, 1.0, size=(size, size)).astype(np.float32)
        cover = content + sensor

        # stego = cover + sparse zero-mean +-1 in textured regions
        mask = _texture_mask(content)
        n_embed = int(payload * mask.sum())
        stego = cover.copy()
        ys, xs = np.where(mask > 0)
        if len(ys) > 0 and n_embed > 0:
            pick = rng.choice(len(ys), size=min(n_embed, len(ys)), replace=False)
            signs = rng.choice([-1.0, 1.0], size=len(pick))
            stego[ys[pick], xs[pick]] += signs

        for arr, lab in ((cover, 0.0), (stego, 1.0)):
            images.append(torch.from_numpy(arr.copy()).unsqueeze(0).float())
            labels.append(lab)
            identities.append(f"img{k}")

    images_t = torch.stack(images, dim=0)                 # (N, 1, H, W)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    return TensorPairDataset(images_t, labels_t, identities), identities
