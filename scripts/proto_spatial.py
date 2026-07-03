"""Prototype spatial-fix validation (probe only; does NOT modify the real model).

Decomposes the plateau along two axes to localize the cause:
  --arch  {convnet, sigma_bn}   backbone: plain conv-BN stack vs SIGMA+'s Mamba
  --pool  {gap, gsp, gspgap}    readout: mean only / higher-moments only / both

convnet+gap learns 0.4bpp weakly; sigma_bn+gsp is flat. The 2x2 (+gspgap) says
whether the killer is the GSP-discards-the-mean readout, the Mamba global scan,
or both. Tracks held-out AUC at scale (identity-disjoint val), pairwise loss.

Usage:
  python scripts/proto_spatial.py --arch sigma_bn --pool gspgap --cover DIR --stego DIR
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sigma.data.dataset import SteganalysisDataset, default_id_from_name
from sigma.models.backbone import MambaBackbone
from sigma.preprocessing import SemanticSuppressor
from sigma.utils.seed import seed_everything


# --------------------------- pooling (faithful to GSP head) --------------------
def pool_descriptor(feats, mode, eps=1e-5):
    parts = []
    for f in feats:
        ff = f.flatten(2).float()                       # (B,C,N)
        mean = ff.mean(2)
        if mode in ("gap", "gspgap"):
            parts.append(mean)
        if mode in ("gsp", "gspgap"):
            centered = ff - mean.unsqueeze(2)
            var = (centered ** 2).mean(2)
            std = (var + eps).sqrt()
            skew = (centered ** 3).mean(2) / (std ** 3 + eps)
            kurt = (centered ** 4).mean(2) / (std ** 4 + eps) - 3.0
            m = torch.cat([var, skew, kurt], 1)
            parts.append(torch.sign(m) * torch.sqrt(m.abs() + 1e-12))   # power-norm
    return torch.cat(parts, 1)


def desc_dim(dims, mode):
    per = (1 if mode in ("gap", "gspgap") else 0) + (3 if mode in ("gsp", "gspgap") else 0)
    return sum(dims) * per


# ------------------------------- architectures ---------------------------------
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        return F.relu(x + self.b2(self.c2(y)), inplace=True)


class Proto(nn.Module):
    def __init__(self, arch, pool, camp=32, depth=4, dim=64, stages=4, force_fallback=False):
        super().__init__()
        self.arch, self.pool = arch, pool
        self.suppressor = SemanticSuppressor(num_srm=30, num_bayar=4)     # fixed
        C = self.suppressor.out_channels
        front = [nn.BatchNorm2d(C), nn.Conv2d(C, camp, 3, padding=1, bias=False),
                 nn.BatchNorm2d(camp), nn.ReLU(True)]
        front += [ResBlock(camp) for _ in range(depth)]
        self.front = nn.Sequential(*front)
        if arch == "sigma_bn":
            self.backbone = MambaBackbone(in_channels=camp, dim=dim, num_stages=stages,
                                          force_fallback=force_fallback)
            self.dims = self.backbone.stage_dims
        else:  # convnet: two more downsampling conv-BN blocks, single feature map
            self.backbone = nn.Sequential(
                nn.Conv2d(camp, dim, 3, padding=1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(True), nn.AvgPool2d(2),
                nn.Conv2d(dim, dim, 3, padding=1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(True), nn.AvgPool2d(2),
                nn.Conv2d(dim, dim, 3, padding=1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(True))
            self.dims = [dim]
        din = desc_dim(self.dims, pool)
        self.norm = nn.LayerNorm(din)
        self.head = nn.Sequential(nn.Linear(din, 256), nn.GELU(), nn.Dropout(0.4), nn.Linear(256, 1))

    def forward(self, x):
        x = self.front(self.suppressor(x))
        feats = self.backbone(x) if self.arch == "sigma_bn" else [self.backbone(x)]
        return self.head(self.norm(pool_descriptor(feats, self.pool)))


# --------------------------------- data / eval ---------------------------------
def load_pairs(cover, stego, ids, crop):
    ds = SteganalysisDataset(cover, stego, crop_size=crop, train=False)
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
    diff = ss.unsqueeze(1) - sc.unsqueeze(0)
    return ((diff > 0).float().mean() + 0.5 * (diff == 0).float().mean()).item(), \
        (ss > sc).float().mean().item(), (ss.mean() - sc.mean()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["convnet", "sigma_bn"], default="sigma_bn")
    ap.add_argument("--pool", choices=["gap", "gsp", "gspgap"], default="gsp")
    ap.add_argument("--cover", required=True); ap.add_argument("--stego", required=True)
    ap.add_argument("--ntr", type=int, default=1400); ap.add_argument("--nva", type=int, default=300)
    ap.add_argument("--crop", type=int, default=128); ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--k", type=int, default=16); ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_everything(42)
    ds = SteganalysisDataset(args.cover, args.stego, crop_size=args.crop, train=False)
    common = sorted(set(default_id_from_name(f) for f in ds.cover_files)
                    & set(default_id_from_name(f) for f in ds.stego_files))
    rng = np.random.RandomState(42); rng.shuffle(common)
    tr, va = common[:args.ntr], common[args.ntr:args.ntr+args.nva]
    cov_tr, ste_tr = (t.to(device) for t in load_pairs(args.cover, args.stego, tr, args.crop))
    cov_va, ste_va = (t.to(device) for t in load_pairs(args.cover, args.stego, va, args.crop))

    model = Proto(args.arch, args.pool).to(device).train()
    print(f"arch={args.arch} pool={args.pool} params={sum(p.numel() for p in model.parameters())/1e6:.3f}M "
          f"train={len(tr)} val={len(va)} crop={args.crop} lr={args.lr}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    bce = nn.BCEWithLogitsLoss()
    P = cov_tr.size(0); t0 = time.time()
    for step in range(args.steps + 1):
        if step % 250 == 0:
            auc, pacc, gap = val_auc(model, cov_va, ste_va)
            print(f"  step {step:4d}  val_AUC={auc:.4f}  val_pair_acc={pacc:.3f}  gap={gap:+.3f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if step == args.steps:
            break
        idx = torch.randperm(P, device=device)[:args.k]
        opt.zero_grad(set_to_none=True)
        lc = model(cov_tr[idx]).squeeze(-1); ls = model(ste_tr[idx]).squeeze(-1)
        loss = F.softplus(-(ls - lc)).mean() + 0.15 * (
            bce(lc, torch.zeros(args.k, device=device)) + bce(ls, torch.ones(args.k, device=device)))
        loss.backward(); opt.step()


if __name__ == "__main__":
    main()
