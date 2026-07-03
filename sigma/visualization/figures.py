"""Publication-quality figure generation.

Every figure is generated from saved run artifacts (``predictions_*.npz``,
metrics JSON, ablation CSV) so figures are reproducible and never contain
invented data. If an artifact is missing, the corresponding function raises a
clear error rather than drawing a fabricated placeholder — the paper carries
LaTeX placeholders for pending figures instead.

Matplotlib is configured for print: vector PDF output, serif fonts, and a
colour-blind-friendly palette.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Colour-blind-friendly (Wong) palette.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]


def _setup():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "serif",
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })


def _load_predictions(run_dir: Path, tag: str):
    path = run_dir / f"predictions_{tag}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"No predictions at {path}. Run evaluation first; do not fabricate curves."
        )
    data = np.load(path)
    return data["y_true"], data["y_score"]


def plot_roc(run_dir: str | Path, tag: str = "test", out: Optional[str] = None) -> str:
    from sklearn.metrics import roc_auc_score, roc_curve
    _setup()
    run_dir = Path(run_dir)
    y_true, y_score = _load_predictions(run_dir, tag)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.plot(fpr, tpr, color=PALETTE[0], lw=1.8, label=f"SIGMA+ (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC")
    ax.legend(loc="lower right")
    fig.tight_layout()
    out = out or str(run_dir / f"roc_{tag}.pdf")
    fig.savefig(out); plt.close(fig)
    return out


def plot_pr(run_dir: str | Path, tag: str = "test", out: Optional[str] = None) -> str:
    from sklearn.metrics import auc as sk_auc
    from sklearn.metrics import precision_recall_curve
    _setup()
    run_dir = Path(run_dir)
    y_true, y_score = _load_predictions(run_dir, tag)
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    pr_auc = sk_auc(rec, prec)

    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.plot(rec, prec, color=PALETTE[1], lw=1.8, label=f"SIGMA+ (AP={pr_auc:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall")
    ax.legend(loc="lower left")
    fig.tight_layout()
    out = out or str(run_dir / f"pr_{tag}.pdf")
    fig.savefig(out); plt.close(fig)
    return out


def plot_confusion(run_dir: str | Path, tag: str = "test", threshold: float = 0.5,
                   out: Optional[str] = None) -> str:
    _setup()
    run_dir = Path(run_dir)
    y_true, y_score = _load_predictions(run_dir, tag)
    y_pred = (y_score >= threshold).astype(int)
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true.astype(int), y_pred):
        cm[t, p] += 1

    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Cover", "Stego"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Cover", "Stego"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    thr = cm.max() / 2 if cm.max() else 0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out = out or str(run_dir / f"confusion_{tag}.pdf")
    fig.savefig(out); plt.close(fig)
    return out


def plot_moment_distributions(cover_feats: np.ndarray, stego_feats: np.ndarray,
                              out: str) -> str:
    """Histogram cover vs. stego for a single feature channel (explainability).

    ``cover_feats`` / ``stego_feats`` are 1-D arrays of activations (e.g. one
    backbone channel over a set of images). Illustrates the variance / tail
    differences the GSP head keys on.
    """
    _setup()
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    bins = np.linspace(
        float(min(cover_feats.min(), stego_feats.min())),
        float(max(cover_feats.max(), stego_feats.max())), 60)
    ax.hist(cover_feats, bins=bins, alpha=0.6, density=True, color=PALETTE[0], label="Cover")
    ax.hist(stego_feats, bins=bins, alpha=0.6, density=True, color=PALETTE[1], label="Stego")
    ax.set_xlabel("Residual activation"); ax.set_ylabel("Density")
    ax.set_title("Feature distribution: cover vs. stego")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out); plt.close(fig)
    return out


def plot_ablation_bar(csv_path: str | Path, out: Optional[str] = None,
                      metric: str = "accuracy") -> str:
    """Bar chart of an ablation from a results CSV with columns ``variant`` + metric."""
    import csv as _csv
    _setup()
    csv_path = Path(csv_path)
    labels, values = [], []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in _csv.DictReader(fh):
            if metric in row and row[metric] not in ("", "nan"):
                labels.append(row.get("variant", row.get("config", "?")))
                values.append(float(row[metric]))
    if not values:
        raise ValueError(f"No '{metric}' values in {csv_path}; nothing to plot.")

    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    xs = np.arange(len(labels))
    ax.bar(xs, values, color=PALETTE[:len(labels)] if len(labels) <= len(PALETTE)
           else PALETTE[0])
    ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"Ablation: {metric}")
    fig.tight_layout()
    out = out or str(csv_path.with_suffix("").as_posix() + f"_{metric}.pdf")
    fig.savefig(out); plt.close(fig)
    return out


def generate_all(run_dir: str | Path, tag: str = "test") -> List[str]:
    """Generate the standard per-run figure set; skip any lacking artifacts."""
    run_dir = Path(run_dir)
    produced: List[str] = []
    for fn in (plot_roc, plot_pr, plot_confusion):
        try:
            produced.append(fn(run_dir, tag))
        except FileNotFoundError as exc:  # pragma: no cover
            print(f"[figures] skipped {fn.__name__}: {exc}")
    return produced
