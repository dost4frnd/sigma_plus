#!/usr/bin/env python3
"""Evaluate a trained SIGMA+ checkpoint on a dataset (incl. cross-dataset).

Example (in-domain test set):
    python scripts/evaluate.py --config configs/default.yaml \
        --checkpoint runs/suniward_0.4/checkpoints/best.pt \
        --cover /data/bossbase/cover --stego /data/bossbase/suniward_0.4 \
        --output runs/suniward_0.4 --tag test

Example (cross-dataset generalisation: train on one embedding, test on another):
    python scripts/evaluate.py --config configs/default.yaml \
        --checkpoint runs/suniward_0.4/checkpoints/best.pt \
        --cover /data/bossbase/cover --stego /data/bossbase/hill_0.4 \
        --output runs/suniward_0.4 --tag cross_hill_0.4

This is how the cross-dataset row(s) in the paper are produced. Numbers remain
placeholders until run on real data.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from sigma.data import SteganalysisDataset, split_by_identity
from sigma.evaluation import evaluate, load_checkpoint
from sigma.models import build_model
from sigma.utils import load_config, seed_everything
from sigma.utils.logging_utils import get_logger

logger = get_logger("sigma.eval.main")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--cover", required=True)
    ap.add_argument("--stego", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--tag", default="test")
    ap.add_argument("--all", action="store_true",
                    help="evaluate on the whole dataset instead of just the test split")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = ap.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    seed_everything(int(cfg.get("seed", 42)), deterministic=cfg.get("deterministic", True))
    device = torch.device(args.device)

    dataset = SteganalysisDataset(
        cover_dir=args.cover, stego_dir=args.stego,
        crop_size=cfg.data.crop_size, train=False,
        to_unit_range=cfg.data.get("to_unit_range", False),
    )
    if args.all:
        indices = list(range(len(dataset)))
    else:
        ids = dataset.get_identities()
        splits = split_by_identity(ids, ratios=tuple(cfg.data.split_ratios),
                                   seed=cfg.get("seed", 42))
        indices = splits["test"]

    model = build_model(cfg.to_dict()).to(device)
    load_checkpoint(model, args.checkpoint, device)
    logger.info("evaluating %d samples with tag=%s", len(indices), args.tag)

    evaluate(model, dataset, indices, device, args.output, tag=args.tag,
             profile=cfg.eval.get("profile", True), input_shape=tuple(cfg.eval.input_shape))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
