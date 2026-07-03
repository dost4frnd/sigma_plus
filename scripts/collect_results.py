#!/usr/bin/env python3
"""Aggregate per-run metrics into a single CSV for the paper's tables/figures.

Walks a directory of runs (each containing ``metrics_<tag>.json``) and writes a
tidy CSV with one row per run. Use for the ablation table and the main results
table.

    python scripts/collect_results.py runs/ablations --tag test \
        --out paper/tables/ablation.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sigma.utils.logging_utils import get_logger, write_csv

logger = get_logger("sigma.collect")

FIELDS = ["variant", "accuracy", "precision", "recall", "f1", "roc_auc",
          "pr_auc", "pe_half", "pe_min", "params_millions", "gflops",
          "latency_ms_mean", "fps"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="directory containing per-run subdirectories")
    ap.add_argument("--tag", default="test")
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    root = Path(args.root)
    rows = []
    for metrics_path in sorted(root.glob(f"*/metrics_{args.tag}.json")):
        with open(metrics_path, encoding="utf-8") as fh:
            payload = json.load(fh)
        m = payload.get("metrics", {})
        prof = payload.get("profile", {})
        rows.append({
            "variant": metrics_path.parent.name,
            "accuracy": m.get("accuracy"),
            "precision": m.get("precision"),
            "recall": m.get("recall"),
            "f1": m.get("f1"),
            "roc_auc": m.get("roc_auc"),
            "pr_auc": m.get("pr_auc"),
            "pe_half": m.get("pe_half"),
            "pe_min": m.get("pe_min"),
            "params_millions": prof.get("params_millions"),
            "gflops": prof.get("gflops"),
            "latency_ms_mean": prof.get("latency_ms_mean"),
            "fps": prof.get("fps"),
        })

    if not rows:
        logger.warning("no metrics_%s.json found under %s", args.tag, root)
        return 1

    write_csv(args.out, rows, fieldnames=FIELDS)
    logger.info("wrote %s with %d rows", args.out, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
