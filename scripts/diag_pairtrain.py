"""Validate pair-constraint training: does it break the 48-pair overfit plateau?

Matched (cover_i, stego_i) with SHARED center crops. Two schemes:
  A) paired-batch + plain BCE (batch composition only)
  B) pairwise loss: -log sigmoid(logit_stego - logit_cover) + w*BCE anchor
     (content cancels in the pairwise gradient; norm-agnostic).

Reports per-pair ranking accuracy (frac where logit_stego > logit_cover) and the
mean cover/stego logit gap. If B drives pair-acc -> ~1.0, pair-constraint is the
fix. fp32.

Usage: python scripts/diag_pairtrain.py --cover DIR --stego DIR [--n 96] [--steps 400]
"""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from sigma.data.dataset import SteganalysisDataset, default_id_from_name
from sigma.models.sigma_plus import build_model
from sigma.utils.config import load_config
from sigma.utils.seed import seed_everything


def load_pairs(cover, stego, n, crop):
    ds = SteganalysisDataset(cover, stego, crop_size=crop, train=False)
    c = {default_id_from_name(f): f for f in ds.cover_files}
    s = {default_id_from_name(f): f for f in ds.stego_files}
    common = sorted(set(c) & set(s))[: n // 2]
    cov = torch.stack([torch.from_numpy(ds._crop(ds._load(c[i])).copy()).unsqueeze(0).float() for i in common])
    ste = torch.stack([torch.from_numpy(ds._crop(ds._load(s[i])).copy()).unsqueeze(0).float() for i in common])
    return cov, ste


def run(scheme, cov, ste, device, steps, lr, k):
    seed_everything(42)
    cfg = load_config("configs/default.yaml")
    model = build_model(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    bce = nn.BCEWithLogitsLoss()
    P = cov.size(0)
    print(f"--- scheme {scheme} ---")
    for step in range(steps):
        idx = torch.randperm(P, device=device)[:k]
        cb, sb = cov[idx], ste[idx]
        opt.zero_grad(set_to_none=True)
        lc = model(cb).squeeze(-1)          # (k,) cover logits
        ls = model(sb).squeeze(-1)          # (k,) stego logits
        if scheme == "A":
            logits = torch.cat([lc, ls])
            y = torch.cat([torch.zeros(k, device=device), torch.ones(k, device=device)])
            loss = bce(logits, y)
        else:  # B: pairwise + BCE anchor
            pair = F.softplus(-(ls - lc)).mean()
            anchor = 0.5 * (bce(lc, torch.zeros(k, device=device)) + bce(ls, torch.ones(k, device=device)))
            loss = pair + 0.3 * anchor
        loss.backward()
        opt.step()
        if step % 40 == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                allc = model(cov).squeeze(-1)
                alls = model(ste).squeeze(-1)
            model.train()
            pair_acc = (alls > allc).float().mean().item()
            thr_acc = (((allc < 0).float().sum() + (alls > 0).float().sum()) / (2 * P)).item()
            print(f"  step {step:3d}  loss={loss.item():.4f}  pair_acc={pair_acc:.3f}  "
                  f"thr_acc={thr_acc:.3f}  gap(mean ls-lc)={(alls.mean()-allc.mean()).item():+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True)
    ap.add_argument("--stego", required=True)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--k", type=int, default=8, help="pairs per batch (batch=2k)")
    ap.add_argument("--crop", type=int, default=256)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cov, ste = load_pairs(args.cover, args.stego, args.n, args.crop)
    cov, ste = cov.to(device), ste.to(device)
    print(f"pairs={cov.size(0)}  batch=2*{args.k}  lr={args.lr}")
    run("A", cov, ste, device, args.steps, args.lr, args.k)
    run("B", cov, ste, device, args.steps, args.lr, args.k)


if __name__ == "__main__":
    main()
