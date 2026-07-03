"""Gradient-flow sanity check: can SIGMA+ learn an EASY statistical task?

class 0 = real cover crop
class 1 = same cover crop + strong additive noise (amp `--noise`, default 8.0),
          which raises per-channel variance -> directly detectable by the `var`
          moment the GSP head already computes.

If the model cannot fit THIS (train acc -> ~1.0), gradient flow / capacity is
broken. If it can, the pipeline is healthy and 0.4bpp is merely a hard signal.

Usage:
  python scripts/diag_gradflow.py --cover DIR [--noise 8] [--steps 200] [--lr 3e-4]
"""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn

from sigma.data.dataset import SteganalysisDataset, default_id_from_name
from sigma.models.sigma_plus import build_model
from sigma.utils.config import load_config
from sigma.utils.seed import seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True)
    ap.add_argument("--noise", type=float, default=8.0)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_everything(42)
    ds = SteganalysisDataset(args.cover, args.cover, crop_size=args.crop, train=False)
    files = sorted({default_id_from_name(f): f for f in ds.cover_files}.values())[: args.n]
    base = torch.stack([torch.from_numpy(ds._crop(ds._load(f)).copy()).unsqueeze(0).float()
                        for f in files])                      # (n,1,H,W)
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(base.shape, generator=g) * args.noise
    x = torch.cat([base, (base + noise).clamp(0, 255)], dim=0).to(device)
    y = torch.cat([torch.zeros(len(base)), torch.ones(len(base))]).unsqueeze(1).to(device)
    print(f"data x={tuple(x.shape)} noise_amp={args.noise}  amp={args.amp}  lr={args.lr}")

    cfg = load_config("configs/default.yaml")
    model = build_model(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    crit = nn.BCEWithLogitsLoss()
    n = x.size(0)
    for step in range(args.steps):
        idx = torch.randperm(n, device=device)[: args.bs]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=args.amp):
            logits = model(x[idx])
            loss = crit(logits, y[idx])
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if step % 20 == 0 or step == args.steps - 1:
            with torch.no_grad():
                acc = ((logits > 0).float() == y[idx]).float().mean().item()
            print(f"  step {step:3d}  loss={loss.item():.4f}  batch_acc={acc:.3f}  "
                  f"logits|max|={logits.float().abs().max().item():.3f}")
    model.eval()
    with torch.no_grad():
        preds = torch.cat([(model(x[i:i + args.bs]) > 0).float().cpu() for i in range(0, n, args.bs)])
    print(f"FINAL full-set acc={(preds == y.cpu()).float().mean().item():.3f}")


if __name__ == "__main__":
    main()
