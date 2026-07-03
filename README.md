# SIGMA+ : Global Statistical Moment Pooling with a Vision Mamba Backbone for Spatial Image Steganalysis

A reproducible reference implementation and IEEE conference paper package for
**SIGMA+**, a spatial-domain image steganalysis model that combines a
noise-residual front-end (fixed SRM + constrained Bayar), a **four-direction
Vision Mamba backbone** (linear-time selective scan), and a **Global Statistical
Pooling** head over higher-order moments (variance, skewness, excess kurtosis)
with a learned adaptive-fusion variant.

> **Status: methods complete, code runnable and tested, experiments not yet run.**
> Every experimental number in the paper is a visible placeholder. This is
> deliberate — see `docs/METHODOLOGY.md` §1 and `docs/REVIEWER_SIMULATION.md`.
> Run the pipeline on a GPU with real data to produce results, then fill the
> paper's tables/figures from the run artifacts. **No numbers are fabricated.**

## What's here

```
SIGMA_Plus_IEEE/
├── sigma/                # the Python package (importable, unit-tested)
│   ├── preprocessing/    # real SRM bank + differentiable Bayar conv + suppressor
│   ├── models/           # SSM backend (+CPU fallback), 4-dir SS2D, backbone,
│   │                     #   GAP/GSP/adaptive pooling, assembled SigmaPlus
│   ├── data/             # dataset, leakage-safe split, synthetic generator
│   ├── training/         # trainer (AMP, grad-accum, cosine LR, checkpoints)
│   ├── evaluation/       # metrics + prediction/figure artifacts
│   ├── visualization/    # ROC/PR/confusion/moment/ablation figures
│   └── utils/            # seeding, config, metrics, profiling
├── configs/              # default + ablation + scan + smoke configs (YAML)
├── scripts/              # train / evaluate / make_figures / prepare_data /
│                         #   run_ablations / collect_results / smoke_test
├── tests/                # pytest: shapes, Bayar constraint, moments, leakage
├── paper/                # IEEE conference paper (IEEEtran), .bib, figures/tables
│                         #   incl. bundled IEEEtran.cls / .bst (also on Overleaf)
└── docs/                 # METHODOLOGY.md (design + math), REVIEWER_SIMULATION.md
```

## Quickstart

### 1. Environment

Python 3.10+. CPU is enough for the smoke test/CI; a CUDA GPU is needed for real
training (and the fast fused Mamba kernel).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# For the fast GPU path also install (on your CUDA machine):
#   pip install mamba-ssm causal-conv1d
# Without these, the pure-PyTorch fallback scan is used automatically (slow).
```

### 2. Verify the pipeline end-to-end (no GPU, no dataset, ~1 min)

```bash
python scripts/smoke_test.py
```

This runs data → leakage-safe split → model → forward/backward → short training →
checkpoint → evaluation → figures, asserting each stage. It uses tiny synthetic
data and the CPU fallback. **Any metric it prints is a plumbing check on
synthetic data, not a scientific result.**

### 3. Prepare real data

```bash
python scripts/prepare_data.py            # prints dataset + embedding guidance
python scripts/prepare_data.py --check \
    --cover /data/bossbase/cover --stego /data/bossbase/suniward_0.4
```

You provide grayscale spatial covers (e.g. BOSSBase 1.01) and matched stego
images produced by a spatial embedding algorithm (S-UNIWARD/WOW/HILL/MiPOD) at a
chosen payload, with stego filenames sharing the cover stem so pairs stay
together across splits.

### 4. Train and evaluate

```bash
python scripts/train.py --config configs/default.yaml \
    --output runs/suniward_0.4 \
    --set data.cover_dir=/data/bossbase/cover \
          data.stego_dir=/data/bossbase/suniward_0.4

python scripts/make_figures.py --run runs/suniward_0.4 --tag test
```

### 5. Ablations and results table

```bash
COVER=/data/bossbase/cover STEGO=/data/bossbase/suniward_0.4 \
    bash scripts/run_ablations.sh
python scripts/collect_results.py runs/ablations --out paper/tables/ablation.csv
```

### 6. Build the paper

On [Overleaf](https://www.overleaf.com) (which provides IEEEtran): upload
`paper/`. Locally:

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The paper uses `\documentclass[conference]{IEEEtran}` (IEEE Xplore conference
format). Fill the placeholders (highlighted in red) from your run artifacts
before submission.

## Tests

```bash
pytest tests/ -q
```

Covers the load-bearing pieces: Bayar constraint correctness + gradient flow,
SRM high-pass (zero-sum) property, population-moment definitions vs. NumPy,
logit-scale stability, and split leakage-safety.

## Design notes / what was fixed

This repository is a corrected, reproducible rebuild of an earlier prototype.
The specific technical issues addressed (random-initialised "SRM", in-place
`.data` Bayar mutation, two- vs. four-direction scan, inconsistent moment
estimators, cover/stego split leakage, missing seeds, non-deterministic
evaluation, higher-order-moment logit explosion, and more) are documented with
fixes in `docs/METHODOLOGY.md` §1.

## License / citation

Add your preferred license. If you use this scaffold, cite the paper once it is
published; until then it is a preprint with pending results.
