"""Learnable overfit probe: does SIGMA+ learn a small REAL cover/stego set?

Compares AMP-on vs AMP-off on the same data/seed and reports, per checkpoint:
train loss, train accuracy, and (AMP) how many optimizer steps GradScaler
actually applied vs skipped because of inf/nan grads.

Usage:
  python scripts/diag_overfit.py --cover DIR --stego DIR [--n 96] [--steps 200]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sigma.data.dataset import SteganalysisDataset, default_id_from_name
from sigma.models.sigma_plus import build_model
from sigma.utils.config import load_config
from sigma.utils.seed import seed_everything


def load_matched(cover, stego, n, crop):
    ds = SteganalysisDataset(cover, stego, crop_size=crop, train=False)
    cover_ids = {default_id_from_name(f): f for f in ds.cover_files}
    stego_ids = {default_id_from_name(f): f for f in ds.stego_files}
    common = sorted(set(cover_ids) & set(stego_ids))[: n // 2]
    print(f"matched pairs available={len(set(cover_ids) & set(stego_ids))}, using {len(common)} pairs")
    imgs, labels = [], []
    for cid in common:
        for path, lab in ((cover_ids[cid], 0.0), (stego_ids[cid], 1.0)):
            arr = ds._crop(ds._load(path))
            imgs.append(torch.from_numpy(arr.copy()).unsqueeze(0).float())
            labels.append(lab)
    x = torch.stack(imgs)
    y = torch.tensor(labels).unsqueeze(1)
    return x, y


def run(device, x, y, use_amp, steps, lr, bs, override=None):
    seed_everything(42)
    cfg = load_config("configs/default.yaml")
    if override:
        override(cfg)
    model = build_model(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.BCEWithLogitsLoss()
    n = x.size(0)
    applied = skipped = 0
    tag = f"AMP={'on ' if use_amp else 'off'}"
    for step in range(steps):
        idx = torch.randperm(n, device=device)[:bs]
        xb, yb = x[idx], y[idx]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(xb)
            loss = crit(logits, yb)
        prev_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if use_amp:
            # step was skipped iff scale decreased (inf/nan grads found)
            if scaler.get_scale() < prev_scale:
                skipped += 1
            else:
                applied += 1
        if step % 20 == 0 or step == steps - 1:
            with torch.no_grad():
                acc = ((logits > 0).float() == yb).float().mean().item()
            print(f"  [{tag}] step {step:3d}  loss={loss.item():.4f}  batch_acc={acc:.3f}  "
                  f"logits|max|={logits.float().abs().max().item():.3f}  scale={scaler.get_scale():.0f}")
    # full-set accuracy
    model.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, n, bs):
            with torch.amp.autocast("cuda", enabled=use_amp):
                lg = model(x[i:i + bs])
            preds.append((lg > 0).float().cpu())
        acc = (torch.cat(preds) == y.cpu()).float().mean().item()
    print(f"  [{tag}] FINAL full-set acc={acc:.3f}  (applied={applied} skipped={skipped})\n")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True)
    ap.add_argument("--stego", required=True)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--crop", type=int, default=256)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = load_matched(args.cover, args.stego, args.n, args.crop)
    x, y = x.to(device), y.to(device)
    print(f"data: x={tuple(x.shape)} range=[{x.min():.0f},{x.max():.0f}]  "
          f"pos={int(y.sum())}/{y.numel()}\n")
    print("=== AMP OFF (fp32) ===")
    run(device, x, y, False, args.steps, args.lr, args.bs)
    print("=== AMP ON (fp16) ===")
    run(device, x, y, True, args.steps, args.lr, args.bs)


if __name__ == "__main__":
    main()
