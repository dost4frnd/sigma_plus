"""Logging, model-profiling and CSV helpers."""

from __future__ import annotations

import csv
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List

import torch


def get_logger(name: str = "sigma", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s",
                                datefmt="%H:%M:%S")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def measure_latency(
    model: torch.nn.Module,
    input_shape,
    device: torch.device,
    warmup: int = 5,
    iters: int = 20,
) -> Dict[str, float]:
    """Measure forward-pass latency and derived FPS.

    Returns mean/median latency in milliseconds and images/second. On CUDA we
    synchronise around the timed region; on CPU we time wall-clock directly.
    """
    model.eval()
    x = torch.randn(*input_shape, device=device)
    is_cuda = device.type == "cuda"

    for _ in range(warmup):
        model(x)
    if is_cuda:
        torch.cuda.synchronize()

    times: List[float] = []
    for _ in range(iters):
        start = time.perf_counter()
        model(x)
        if is_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)

    times_t = torch.tensor(times)
    batch = input_shape[0]
    mean_ms = float(times_t.mean())
    return {
        "latency_ms_mean": mean_ms,
        "latency_ms_median": float(times_t.median()),
        "fps": batch / (mean_ms / 1000.0) if mean_ms > 0 else float("nan"),
        "batch_size": float(batch),
    }


def try_profile_flops(model: torch.nn.Module, input_shape, device: torch.device) -> Dict[str, float]:
    """Best-effort GFLOPs/param count.

    Uses ``thop`` if installed. GFLOPs are intentionally reported as "not
    available" rather than guessed if ``thop`` is missing, because the selective
    scan's FLOP count is easy to get wrong by hand. Note: custom CUDA kernels
    (mamba_ssm) are opaque to ``thop``; treat the number as an approximation of
    the non-kernel parts and state that caveat in the paper.
    """
    params = count_parameters(model)
    out: Dict[str, float] = {"params_millions": params / 1e6}
    try:
        from thop import profile  # type: ignore

        model.eval()
        x = torch.randn(*input_shape, device=device)
        macs, _ = profile(model, inputs=(x,), verbose=False)
        out["gflops"] = float(macs) * 2.0 / 1e9  # MACs -> FLOPs
    except Exception:
        out["gflops"] = float("nan")
    return out


@contextmanager
def cuda_memory_scope(device: torch.device):
    """Context manager that yields peak CUDA memory (MB) used inside it."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    stats: Dict[str, float] = {}
    try:
        yield stats
    finally:
        if is_cuda:
            stats["peak_mb"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        else:
            stats["peak_mb"] = float("nan")


def write_csv(path: str | Path, rows: Iterable[Dict[str, object]], fieldnames: List[str] | None = None) -> None:
    rows = list(rows)
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
