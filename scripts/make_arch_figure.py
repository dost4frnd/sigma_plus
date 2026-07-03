#!/usr/bin/env python3
"""Generate paper figures that are NOT run-artifact tables:

  * paper/figures/architecture.pdf   -- the end-to-end SIGMA+ pipeline schematic
  * paper/figures/training_dynamics.pdf -- validation AUC vs epoch, read live from
    a training log (shows the warm-up plateau -> breakthrough that motivates the
    signal-conditioning components). Regenerate after the run finishes.

Colours are the colourblind-safe Okabe--Ito hues (distinct in greyscale too);
the schematic is a diagram, the AUC plot is a single-series line (no legend).

Usage:
  python scripts/make_arch_figure.py [--log runs/suniward_0.4_pairfix/train.log]
                                     [--outdir paper/figures]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "dejavuserif",
    "pdf.fonttype": 42,          # embed TrueType (editable, no Type3 warnings)
    "axes.linewidth": 0.6,
})

# Okabe-Ito tints: (fill, edge). Distinct in greyscale via lightness.
BLUE   = ("#D6E6F5", "#0072B2")
GREEN  = ("#CDEBDC", "#009E73")
PURPLE = ("#ECD9EE", "#B45CA0")
ORANGE = ("#FBE6C7", "#E69F00")
GREY   = ("#ECECEC", "#666666")
INK    = "#1a1a1a"


def _box(ax, xc, yc, w, h, fill, edge, title, subtitle, badge=None):
    ax.add_patch(FancyBboxPatch(
        (xc - w / 2, yc - h / 2), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.018",
        linewidth=1.1, facecolor=fill, edgecolor=edge, zorder=2))
    ax.text(xc, yc + h * 0.24, title, ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=INK, zorder=3)
    ax.text(xc, yc - h * 0.22, subtitle, ha="center", va="center",
            fontsize=6.5, color=INK, zorder=3)
    if badge:
        ax.text(xc + w / 2 - 0.012, yc + h / 2 - 0.012, badge, ha="right", va="top",
                fontsize=5.6, style="italic", color=edge, zorder=3)


def _arrow(ax, x, y0, y1, label=None):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=9,
                                 linewidth=1.0, color="#444444", zorder=1))
    if label:
        ax.text(x + 0.02, (y0 + y1) / 2, label, ha="left", va="center",
                fontsize=5.6, color="#555555", style="italic", zorder=3)


def architecture(outdir: Path):
    fig, ax = plt.subplots(figsize=(3.35, 6.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    xc, w = 0.5, 0.9
    # (y_center, height, colors, title, subtitle, badge)
    rows = [
        (0.955, 0.070, GREY,   "Input", r"grayscale $x\in\mathbb{R}^{1\times H\times W}$  (raw $[0,255]$)", None),
        (0.820, 0.100, BLUE,   "Phase 1 · Semantic Suppressor",
         "fixed SRM bank  $\\Vert$  constrained Bayar conv", None),
        (0.660, 0.100, GREEN,  "Phase 1.5 · Residual Amplifier",
         "BatchNorm  $\\rightarrow$  [Conv–BN–ReLU]$\\times L$ (residual)", "conditioning"),
        (0.480, 0.115, PURPLE, "Phase 2 · Vision Mamba Backbone",
         "stem $\\rightarrow$ [ VSS: 4-dir SS2D + MLP $\\rightarrow$ $\\downarrow$2 ]$\\times S$", None),
        (0.300, 0.115, ORANGE, "Phase 3 · Global Statistical Pooling",
         "per scale: mean, variance, skew, kurtosis\n$\\rightarrow$ power-norm $\\rightarrow$ concat", "novelty"),
        (0.140, 0.095, GREY,   "Phase 4 · Classifier",
         "LayerNorm  $\\rightarrow$  MLP  $\\rightarrow$  logit", None),
    ]
    # label on each arrow = tensor produced by the box ABOVE it (its source)
    shapes = ["", r"$R:(K{+}M)\times H\times W$", r"$R':C_a\times H\times W$",
              r"$\{F_s\}$ multi-scale", r"$d$: descriptor"]
    for (yc, h, (fill, edge), title, sub, badge) in rows:
        _box(ax, xc, yc, w, h, fill, edge, title, sub, badge)
    # arrows between consecutive boxes
    for i in range(len(rows) - 1):
        y_top = rows[i][0] - rows[i][1] / 2
        y_bot = rows[i + 1][0] + rows[i + 1][1] / 2
        _arrow(ax, xc, y_top, y_bot, shapes[i])
    # output decision (Phase 4 emits the logit o)
    y_last = rows[-1][0] - rows[-1][1] / 2
    _arrow(ax, xc, y_last, 0.052, r"$o$: logit")
    ax.text(xc, 0.03, "cover  /  stego  (BCE, threshold 0)", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.005)
    out = outdir / "architecture.pdf"
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


def parse_log(log: Path):
    pat = re.compile(r"epoch (\d+)/\d+\s+loss=([\d.]+)\s+val_acc=([\d.]+)%\s+"
                     r"val_P_E=([\d.]+)\s+val_AUC=([\d.]+)")
    ep, auc = [], []
    for line in log.read_text().splitlines():
        m = pat.search(line)
        if m:
            ep.append(int(m.group(1))); auc.append(float(m.group(5)))
    return ep, auc


def training_dynamics(outdir: Path, log: Path):
    if not log.exists():
        print("no log at", log, "- skipping training_dynamics"); return
    ep, auc = parse_log(log)
    if len(ep) < 2:
        print("too few epochs - skipping training_dynamics"); return
    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    ax.axhline(0.5, ls=(0, (4, 3)), lw=0.8, color="#9a9a9a", zorder=1)
    ax.text(ep[-1], 0.505, "chance", ha="right", va="bottom", fontsize=6, color="#7a7a7a")
    warm = [e for e in ep if e <= 2]
    if warm:
        ax.axvspan(0.5, max(warm) + 0.5, color="#f0f0f0", zorder=0)
        ax.text(max(warm) / 2 + 0.5, 0.505, "warm-up", ha="center", va="bottom",
                fontsize=6, color="#8a8a8a")
    ax.plot(ep, auc, "-o", color="#0072B2", lw=1.8, ms=4.5, mfc="white",
            mec="#0072B2", mew=1.2, zorder=3)
    # annotate breakthrough at first epoch whose AUC jumps > 0.02 above chance
    for i in range(1, len(auc)):
        if auc[i] - auc[i - 1] > 0.03:
            ax.annotate("breakthrough", (ep[i], auc[i]), (ep[i] + 0.3, auc[i] - 0.06),
                        fontsize=6, color="#444", arrowprops=dict(
                            arrowstyle="->", lw=0.7, color="#888"))
            break
    ax.set_xlabel("epoch", fontsize=8)
    ax.set_ylabel("validation ROC-AUC", fontsize=8)
    ax.set_ylim(0.48, max(0.7, max(auc) + 0.04))
    ax.set_xlim(0.5, ep[-1] + 0.5)
    ax.grid(axis="y", lw=0.4, color="#e6e6e6", zorder=0)
    ax.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    out = outdir / "training_dynamics.pdf"
    fig.savefig(out); plt.close(fig)
    print(f"wrote {out}  ({len(ep)} epochs, last AUC={auc[-1]:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="runs/suniward_0.4_pairfix/train.log")
    ap.add_argument("--outdir", default="paper/figures")
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    architecture(outdir)
    training_dynamics(outdir, Path(args.log))


if __name__ == "__main__":
    main()
