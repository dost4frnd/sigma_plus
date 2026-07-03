#!/usr/bin/env python3
"""End-to-end smoke test for the SIGMA+ pipeline.

Runs the entire pipeline on tiny synthetic data with the pure-PyTorch SSM
fallback, so it works on any machine (no GPU, no ``mamba_ssm``, no dataset
download) in seconds. It exercises, and asserts on, every stage:

    seeding -> synthetic data -> leakage-safe split -> model build
      -> forward/backward -> short training -> checkpointing
      -> evaluation + metrics -> figure generation

IMPORTANT: this verifies *plumbing*, not science. Metrics here are computed on
synthetic random-ish data and must never be reported in the paper. A pass means
"the code runs and integrates end-to-end", nothing more.

Exit code 0 = all stages passed; non-zero = a stage failed.

Usage:
    python scripts/smoke_test.py [--config configs/smoke.yaml] [--keep]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

# Make the package importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from sigma.data import (assert_no_identity_overlap, make_synthetic_dataset,
                        split_by_identity)
from sigma.evaluation import evaluate
from sigma.models import SigmaPlus, mamba_available
from sigma.training import train_model
from sigma.utils import load_config, seed_everything
from sigma.utils.logging_utils import count_parameters, get_logger
from sigma.visualization import generate_all

logger = get_logger("sigma.smoke")


def _check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    logger.info("[%s] %s %s", status, name, detail)
    if not condition:
        raise AssertionError(f"Smoke stage failed: {name} {detail}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"))
    ap.add_argument("--keep", action="store_true", help="keep the temp output dir")
    args = ap.parse_args()

    logger.info("mamba_ssm available: %s (fallback used if False)", mamba_available())
    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 0)), deterministic=cfg.get("deterministic", True))

    device = torch.device("cpu")  # smoke test is CPU-only by design
    workdir = Path(tempfile.mkdtemp(prefix="sigma_smoke_"))
    logger.info("working dir: %s", workdir)

    # --- 1. synthetic data ---
    n_pairs = 16
    dataset, ids = make_synthetic_dataset(n_pairs=n_pairs, size=cfg.data.crop_size, seed=0)
    _check("synthetic_data", len(dataset) == 2 * n_pairs, f"(n={len(dataset)})")

    # --- 2. leakage-safe split ---
    splits = split_by_identity(ids, ratios=tuple(cfg.data.split_ratios), seed=cfg.get("seed", 0))
    assert_no_identity_overlap(ids, splits)  # raises on leakage
    _check("leakage_safe_split", all(len(v) > 0 for v in splits.values()),
           f"sizes={{{', '.join(f'{k}:{len(v)}' for k,v in splits.items())}}}")

    # --- 3. model build ---
    model = SigmaPlus(cfg=cfg.model.to_dict()).to(device)
    n_params = count_parameters(model)
    _check("model_build", n_params > 0, f"({n_params/1e6:.3f}M params, in_dim={model.classifier_in})")

    # --- 4. forward + backward ---
    x = torch.randn(4, 1, cfg.data.crop_size, cfg.data.crop_size)
    logits = model(x)
    _check("forward_shape", tuple(logits.shape) == (4, 1), f"got {tuple(logits.shape)}")
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
    loss.backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    _check("backward_grads", has_grad, "(finite grads present)")

    # --- 5. short training + checkpoint ---
    model = SigmaPlus(cfg=cfg.model.to_dict()).to(device)  # fresh model
    summary = train_model(model, dataset, splits, cfg.to_dict(), device, workdir)
    ckpt = workdir / "checkpoints" / "last.pt"
    _check("training_ran", (workdir / "train_summary.json").exists(),
           f"(best_epoch={summary.get('best_epoch')})")
    _check("checkpoint_saved", ckpt.exists(), f"({ckpt.name})")

    # --- 6. evaluation + metrics ---
    payload = evaluate(model, dataset, splits["test"], device, workdir, tag="test",
                       profile=True, input_shape=tuple(cfg.eval.input_shape))
    m = payload["metrics"]
    metric_keys = {"accuracy", "precision", "recall", "f1", "roc_auc", "pe_min"}
    _check("metrics_present", metric_keys.issubset(m.keys()), f"(keys ok)")
    _check("metrics_finite", np.isfinite(m["accuracy"]),
           f"(acc={m['accuracy']*100:.1f}% on SYNTHETIC data — not a result)")
    _check("profiling", "profile" in payload and payload["profile"]["params_millions"] > 0,
           f"({payload['profile']['params_millions']:.3f}M params)")

    # --- 7. figures from saved artifacts ---
    figs = generate_all(workdir, tag="test")
    _check("figures_generated", len(figs) >= 1, f"({len(figs)} figure(s))")

    logger.info("")
    logger.info("=" * 60)
    logger.info("SMOKE TEST PASSED — pipeline integrates end-to-end.")
    logger.info("Reminder: numbers above are on SYNTHETIC data (plumbing check),")
    logger.info("not scientific results. Real numbers require real data + GPU.")
    logger.info("=" * 60)

    if not args.keep:
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)
    else:
        logger.info("artifacts kept in %s", workdir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as exc:
        logger.error("SMOKE TEST FAILED: %s", exc)
        raise SystemExit(1)
