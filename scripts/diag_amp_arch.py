"""Test the ARCHITECTURAL hypothesis (probe only; does NOT touch the real model).

Claim: the plateau is caused by global pooling washing out a ~1e-4 signal, and
the missing ingredient is a trainable, BatchNorm-normalized amplifier on the
residual BEFORE the backbone (content whitening + learnable stego gain), a la
SRNet. GSP head is kept. If this overfits the 48 real 0.4bpp pairs that plain
and pair-trained SIGMA+ could not, the fix is architectural.

We insert `BN -> [Conv3x3 -> BN -> ReLU] x L` between the fixed suppressor and
the backbone stem (channel count preserved), then train with the pairwise loss.

Usage: python scripts/diag_amp_arch.py --cover DIR --stego DIR [--layers 3]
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


def make_amplifier(C, layers):
    mods = [nn.BatchNorm2d(C)]                       # whiten content per-channel
    for _ in range(layers):
        mods += [nn.Conv2d(C, C, 3, padding=1), nn.BatchNorm2d(C), nn.ReLU(inplace=True)]
    return nn.Sequential(*mods)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True)
    ap.add_argument("--stego", required=True)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--crop", type=int, default=256)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_everything(42)
    cov, ste = load_pairs(args.cover, args.stego, args.n, args.crop)
    cov, ste = cov.to(device), ste.to(device)

    cfg = load_config("configs/default.yaml")
    model = build_model(cfg).to(device)
    C = model.suppressor.out_channels
    # Insert trainable BN amplifier between fixed suppressor and backbone stem.
    model.suppressor = nn.Sequential(model.suppressor, make_amplifier(C, args.layers)).to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    bce = nn.BCEWithLogitsLoss()
    P = cov.size(0)
    print(f"pairs={P}  amplifier: BN + {args.layers}x(Conv-BN-ReLU) on C={C}  "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.3f}M")
    for step in range(args.steps):
        idx = torch.randperm(P, device=device)[: args.k]
        opt.zero_grad(set_to_none=True)
        lc = model(cov[idx]).squeeze(-1)
        ls = model(ste[idx]).squeeze(-1)
        pair = F.softplus(-(ls - lc)).mean()
        anchor = 0.5 * (bce(lc, torch.zeros(args.k, device=device)) + bce(ls, torch.ones(args.k, device=device)))
        loss = pair + 0.3 * anchor
        loss.backward()
        opt.step()
        if step % 30 == 0 or step == args.steps - 1:
            model.eval()
            with torch.no_grad():
                allc = model(cov).squeeze(-1); alls = model(ste).squeeze(-1)
            model.train()
            pair_acc = (alls > allc).float().mean().item()
            thr_acc = (((allc < 0).float().sum() + (alls > 0).float().sum()) / (2 * P)).item()
            print(f"  step {step:3d}  loss={loss.item():.4f}  pair_acc={pair_acc:.3f}  "
                  f"thr_acc={thr_acc:.3f}  gap={(alls.mean()-allc.mean()).item():+.3f}")


if __name__ == "__main__":
    main()
