"""Decisive test for pair-constraint training: does it work AT SCALE?

Unlike the 48-pair overfit (which needs memorization of a localized signal that
global pooling destroys), this trains on many matched pairs so the content
confound cancels across pairs while the consistent stego shift accumulates —
the actual mechanism of steganalysis. Tracks held-out AUC on unseen pairs.

Identity-disjoint train/val (a pair's cover+stego share identity => same split).
fp32. Pairwise loss + BCE anchor, shared crops.

Usage:
  python scripts/diag_pairscale.py --cover DIR --stego DIR \
      [--ntr 1400 --nva 300 --crop 128 --steps 1500 --k 16 --lr 5e-4]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sigma.data.dataset import SteganalysisDataset, default_id_from_name
from sigma.models.sigma_plus import build_model
from sigma.utils.config import load_config
from sigma.utils.seed import seed_everything


def load_pairs(cover, stego, ids, crop, train):
    ds = SteganalysisDataset(cover, stego, crop_size=crop, train=train)
    c = {default_id_from_name(f): f for f in ds.cover_files}
    s = {default_id_from_name(f): f for f in ds.stego_files}
    cov = torch.stack([torch.from_numpy(ds._crop(ds._load(c[i])).copy()).unsqueeze(0).float() for i in ids])
    ste = torch.stack([torch.from_numpy(ds._crop(ds._load(s[i])).copy()).unsqueeze(0).float() for i in ids])
    return cov, ste


@torch.no_grad()
def val_auc(model, cov, ste, bs=64):
    model.eval()
    sc = torch.cat([model(cov[i:i+bs]).squeeze(-1) for i in range(0, cov.size(0), bs)])
    ss = torch.cat([model(ste[i:i+bs]).squeeze(-1) for i in range(0, ste.size(0), bs)])
    model.train()
    # AUC = P(stego score > cover score) over all cross pairs (balanced Mann-Whitney)
    diff = ss.unsqueeze(1) - sc.unsqueeze(0)
    auc = ((diff > 0).float().mean() + 0.5 * (diff == 0).float().mean()).item()
    pair_acc = (ss > sc).float().mean().item()   # matched-pair ranking (aligned ids)
    return auc, pair_acc, ss.mean().item() - sc.mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True)
    ap.add_argument("--stego", required=True)
    ap.add_argument("--ntr", type=int, default=1400)
    ap.add_argument("--nva", type=int, default=300)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_everything(42)
    ds = SteganalysisDataset(args.cover, args.stego, crop_size=args.crop, train=False)
    common = sorted(set(default_id_from_name(f) for f in ds.cover_files)
                    & set(default_id_from_name(f) for f in ds.stego_files))
    rng = np.random.RandomState(42); rng.shuffle(common)
    tr_ids = common[: args.ntr]
    va_ids = common[args.ntr: args.ntr + args.nva]
    print(f"train pairs={len(tr_ids)}  val pairs={len(va_ids)}  crop={args.crop}  (identity-disjoint)")

    cov_tr, ste_tr = load_pairs(args.cover, args.stego, tr_ids, args.crop, False)
    cov_va, ste_va = load_pairs(args.cover, args.stego, va_ids, args.crop, False)
    cov_tr, ste_tr = cov_tr.to(device), ste_tr.to(device)
    cov_va, ste_va = cov_va.to(device), ste_va.to(device)

    cfg = load_config("configs/default.yaml")
    model = build_model(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    bce = nn.BCEWithLogitsLoss()
    P = cov_tr.size(0)
    t0 = time.time()
    for step in range(args.steps + 1):
        if step % 150 == 0:
            auc, pacc, gap = val_auc(model, cov_va, ste_va)
            print(f"  step {step:4d}  val_AUC={auc:.4f}  val_pair_acc={pacc:.3f}  "
                  f"gap={gap:+.3f}  ({(time.time()-t0):.0f}s)", flush=True)
        if step == args.steps:
            break
        idx = torch.randperm(P, device=device)[: args.k]
        opt.zero_grad(set_to_none=True)
        lc = model(cov_tr[idx]).squeeze(-1)
        ls = model(ste_tr[idx]).squeeze(-1)
        loss = F.softplus(-(ls - lc)).mean() + 0.3 * 0.5 * (
            bce(lc, torch.zeros(args.k, device=device)) + bce(ls, torch.ones(args.k, device=device)))
        loss.backward()
        opt.step()


if __name__ == "__main__":
    main()
