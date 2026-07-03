"""Reproducibility helpers.

The original prototype set no seeds anywhere, which made every run
(weight init, ``random_split``, dropout, dataloader shuffling, augmentation)
non-deterministic. This module centralises seeding so a single call at the top
of every entry point makes a run repeatable.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Seed all RNGs used in the pipeline.

    Parameters
    ----------
    seed:
        The integer seed applied to ``random``, ``numpy`` and ``torch``.
    deterministic:
        If ``True``, request deterministic cuDNN kernels. This can slow training
        but removes a large source of run-to-run variance. On some GPUs a few
        ops have no deterministic implementation; we therefore use
        ``warn_only=True`` so the run continues (with a warning) rather than
        crashing.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # cuBLAS determinism for matmul-heavy ops (needs to be set before CUDA init
        # to be fully effective; setting here is a best-effort fallback).
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # pragma: no cover - older torch without the kwarg
            pass


def seed_worker(worker_id: int) -> None:  # pragma: no cover - exercised only with workers
    """DataLoader ``worker_init_fn`` for reproducible multi-worker loading.

    PyTorch seeds each worker's base RNG from the main process, but ``numpy`` and
    ``random`` inside a worker are not seeded automatically. This restores that.
    """
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int = 42) -> torch.Generator:
    """Return a seeded ``torch.Generator`` for use with ``DataLoader``/splits."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g
