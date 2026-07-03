"""Can SIGMA+ overfit a SMALL set of REAL matched cover/stego pairs?

fp32, many steps, higher LR. If train acc climbs well above 0.5, the 0.4bpp
signal IS extractable by this architecture (full training is a matter of
scale/time). If it stays pinned at 0.5 even memorizing ~48 pairs, the front-end
SNR is the limiter. Also reports the SNR of the suppressor output: variance of
the stego-vs-cover difference vs variance of the content residual.

Usage:
  python scripts/diag_overfit_real.py --cover DIR --stego DIR [--n 96] [--steps 600] [--lr 5e-4]
"""
from __future__ import annotations

import argparse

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
    cov, ste = [], []
    for cid in common:
        cov.append(torch.from_numpy(ds._crop(ds._load(cover_ids[cid])).copy()).unsqueeze(0).float())
        ste.append(torch.from_numpy(ds._crop(ds._load(stego_ids[cid])).copy()).unsqueeze(0).float())
    cov, ste = torch.stack(cov), torch.stack(ste)
    return cov, ste


def report_snr(model, cov, ste, device):
    """How strong is the stego signal in the suppressor output vs content?"""
    with torch.no_grad():
        sc = model.suppressor(cov.to(device))
        ss = model.suppressor(ste.to(device))
    diff = (ss - sc)
    print(f"suppressor out: content|std|={sc.std().item():.3f}  "
          f"stego-diff|std|={diff.std().item():.4f}  "
          f"SNR(diff/content)={(diff.std()/sc.std()).item():.5f}")
    # pixel-domain payload check
    dpix = (ste - cov)
    print(f"pixel diff: nonzero frac={(dpix != 0).float().mean().item():.4f}  "
          f"|max|={dpix.abs().max().item():.1f}  mean|nz|="
          f"{dpix[dpix != 0].abs().mean().item() if (dpix != 0).any() else 0:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True)
    ap.add_argument("--stego", required=True)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--crop", type=int, default=256)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_everything(42)
    cov, ste = load_matched(args.cover, args.stego, args.n, args.crop)
    print(f"pairs={cov.size(0)}")
    x = torch.cat([cov, ste]).to(device)
    y = torch.cat([torch.zeros(cov.size(0)), torch.ones(ste.size(0))]).unsqueeze(1).to(device)

    cfg = load_config("configs/default.yaml")
    model = build_model(cfg).to(device)
    report_snr(model, cov, ste, device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    crit = nn.BCEWithLogitsLoss()
    n = x.size(0)
    for step in range(args.steps):
        idx = torch.randperm(n, device=device)[: args.bs]
        opt.zero_grad(set_to_none=True)
        logits = model(x[idx])
        loss = crit(logits, y[idx])
        loss.backward()
        opt.step()
        if step % 40 == 0 or step == args.steps - 1:
            model.eval()
            with torch.no_grad():
                preds = torch.cat([(model(x[i:i + args.bs]) > 0).float() for i in range(0, n, args.bs)])
            full_acc = (preds == y).float().mean().item()
            model.train()
            print(f"  step {step:3d}  loss={loss.item():.4f}  full_acc={full_acc:.3f}  "
                  f"logits|max|={logits.float().abs().max().item():.2f}")


if __name__ == "__main__":
    main()
