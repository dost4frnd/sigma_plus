#!/usr/bin/env python3
"""Train SIGMA+ on a real steganalysis dataset.

Example:
    python scripts/train.py --config configs/default.yaml \
        --set data.cover_dir=/data/bossbase/cover \
              data.stego_dir=/data/bossbase/suniward_0.4 \
        --output runs/suniward_0.4

Datasets are NOT downloaded here; prepare them first with
``scripts/prepare_data.py`` (or point at your own directories). Results are
written under ``--output``; the paper's tables/figures are filled from these
artifacts once you have run on real data.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import Subset

from sigma.data import (PairedSteganalysisDataset, SteganalysisDataset,
                        assert_no_identity_overlap, split_by_identity)
from sigma.evaluation import evaluate
from sigma.models import build_model, mamba_available
from sigma.training import train_model
from sigma.utils import load_config, seed_everything
from sigma.utils.logging_utils import count_parameters, get_logger

logger = get_logger("sigma.train.main")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True, help="output/run directory")
    ap.add_argument("--set", nargs="*", default=[], dest="overrides",
                    help="config overrides, e.g. train.epochs=80 model.pooling=gsp_adaptive")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    seed_everything(int(cfg.get("seed", 42)), deterministic=cfg.get("deterministic", True))
    device = torch.device(args.device)

    logger.info("device=%s  mamba_ssm=%s", device, mamba_available())
    if device.type == "cuda" and not mamba_available():
        logger.warning("CUDA is available but mamba_ssm is NOT installed; the pure-PyTorch "
                       "fallback will be used (much slower). Install mamba-ssm + causal-conv1d "
                       "for the fast path.")

    if cfg.data.cover_dir is None or cfg.data.stego_dir is None:
        raise SystemExit("Set data.cover_dir and data.stego_dir (via --set or the config).")

    dataset = SteganalysisDataset(
        cover_dir=cfg.data.cover_dir,
        stego_dir=cfg.data.stego_dir,
        crop_size=cfg.data.crop_size,
        train=True,
        to_unit_range=cfg.data.get("to_unit_range", False),
    )
    ids = dataset.get_identities()
    splits = split_by_identity(ids, ratios=tuple(cfg.data.split_ratios), seed=cfg.get("seed", 42))
    assert_no_identity_overlap(ids, splits)
    logger.info("dataset=%d  splits: train=%d val=%d test=%d",
                len(dataset), len(splits["train"]), len(splits["val"]), len(splits["test"]))

    model = build_model(cfg.to_dict()).to(device)
    logger.info("model params: %.3fM  classifier_in=%d", count_parameters(model) / 1e6,
                model.classifier_in)

    # Deterministic (eval-transform) view of the same data: used for the
    # per-epoch validation loader and the final test evaluation, so checkpoint
    # selection/early stopping are not run on randomly augmented images.
    eval_dataset = SteganalysisDataset(
        cover_dir=cfg.data.cover_dir, stego_dir=cfg.data.stego_dir,
        crop_size=cfg.data.crop_size, train=False,
        to_unit_range=cfg.data.get("to_unit_range", False),
    )

    # Pair-constraint training (optional): build a matched-pair training view
    # restricted to the train-split identities. Validation/eval remain the
    # unpaired deterministic view above, so metrics/splits are unchanged.
    paired_train_dataset = None
    if bool(cfg.train.get("pair", False)):
        paired = PairedSteganalysisDataset(
            cover_dir=cfg.data.cover_dir, stego_dir=cfg.data.stego_dir,
            crop_size=cfg.data.crop_size, train=True,
            to_unit_range=cfg.data.get("to_unit_range", False),
        )
        # Keep only pairs whose base image is in the train split; because that
        # split is already identity-safe, the paired training set inherits the
        # leakage-free guarantee (no val/test base image can appear here).
        train_ids = {ids[i] for i in splits["train"]}
        keep = [i for i, s in enumerate(paired.get_identities()) if s in train_ids]
        paired_train_dataset = Subset(paired, keep)
        logger.info("pair-constraint: %d matched training pairs", len(keep))

    train_model(model, dataset, splits, cfg.to_dict(), device, args.output,
                eval_dataset=eval_dataset, paired_train_dataset=paired_train_dataset)

    # Final test-set evaluation using the best checkpoint.
    best = Path(args.output) / "checkpoints" / "best.pt"
    if best.exists():
        ckpt = torch.load(best, map_location=device)
        model.load_state_dict(ckpt["model"])
        logger.info("loaded best checkpoint from epoch %s", ckpt.get("epoch"))
    evaluate(model, eval_dataset, splits["test"], device, args.output, tag="test",
             profile=cfg.eval.get("profile", True), input_shape=tuple(cfg.eval.input_shape))
    logger.info("done. artifacts in %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
