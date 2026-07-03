#!/usr/bin/env python3
"""Generate publication figures from a run's saved artifacts.

    python scripts/make_figures.py --run runs/suniward_0.4 --tag test

Figures are derived only from ``predictions_<tag>.npz`` and result CSVs produced
by training/evaluation, so they never contain fabricated data. If an artifact is
missing the corresponding figure is skipped with a message.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sigma.visualization import generate_all, plot_ablation_bar
from sigma.utils.logging_utils import get_logger

logger = get_logger("sigma.figures")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory containing predictions_*.npz")
    ap.add_argument("--tag", default="test")
    ap.add_argument("--ablation-csv", default=None,
                    help="optional ablation results CSV to plot as a bar chart")
    ap.add_argument("--ablation-metric", default="accuracy")
    args = ap.parse_args()

    produced = generate_all(args.run, tag=args.tag)
    for p in produced:
        logger.info("wrote %s", p)

    if args.ablation_csv:
        out = plot_ablation_bar(args.ablation_csv, metric=args.ablation_metric)
        logger.info("wrote %s", out)

    if not produced and not args.ablation_csv:
        logger.warning("no figures produced — run training/evaluation first")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
