"""Evaluation entry point used by scripts and the smoke test."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from ..utils.logging_utils import get_logger, measure_latency, try_profile_flops
from ..utils.metrics import compute_metrics

logger = get_logger("sigma.eval")


@torch.no_grad()
def collect_predictions(model, dataset: Dataset, indices, device, batch_size: int = 16):
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False)
    scores, targets = [], []
    model.eval()
    for images, labels in loader:
        images = images.to(device)
        probs = torch.sigmoid(model(images)).squeeze(-1)
        scores.append(probs.detach().cpu().numpy())
        targets.append(labels.squeeze(-1).cpu().numpy())
    return np.concatenate(targets), np.concatenate(scores)


def evaluate(
    model,
    dataset: Dataset,
    indices,
    device: torch.device,
    output_dir: str | Path,
    tag: str = "test",
    profile: bool = True,
    input_shape=(1, 1, 256, 256),
) -> Dict[str, object]:
    """Run evaluation on ``indices`` and persist metrics + curves.

    Returns the metric dict. Also profiles params/GFLOPs/latency if ``profile``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true, y_score = collect_predictions(model, dataset, indices, device)
    result = compute_metrics(y_true, y_score, with_curves=True)
    metrics = result.to_dict()
    logger.info("[%s] %s", tag, result.summary())

    payload: Dict[str, object] = {"tag": tag, "metrics": metrics,
                                  "roc": result.roc, "pr": result.pr}

    if profile:
        prof = try_profile_flops(model, input_shape, device)
        lat = measure_latency(model, input_shape, device, warmup=2, iters=5)
        payload["profile"] = {**prof, **lat}

    with open(output_dir / f"metrics_{tag}.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    # also save raw predictions for later curve/figure generation
    np.savez(output_dir / f"predictions_{tag}.npz", y_true=y_true, y_score=y_score)
    return payload


def load_checkpoint(model, path: str | Path, device: torch.device):
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    return model
