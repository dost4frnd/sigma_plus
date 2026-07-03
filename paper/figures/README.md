# Figures

These figures are generated from run artifacts — do not hand-draw or invent them.

- `roc_test.pdf`, `pr_test.pdf`, `confusion_test.pdf` — produced by
  `python scripts/make_figures.py --run <run_dir> --tag test`.
- `architecture.pdf` — the 4-phase pipeline diagram (draw once; e.g. in
  draw.io/TikZ). This is the only figure not auto-generated.
- Ablation bar chart — `scripts/make_figures.py ... --ablation-csv ...`.

Until a run exists, `main.tex` shows visible PLACEHOLDER boxes for each.
