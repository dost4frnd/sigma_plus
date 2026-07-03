# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

SIGMA+: a spatial-domain image steganalysis model (cover vs. stego binary classifier)
paired with an IEEE conference paper. It combines a fixed-SRM + learned-Bayar noise
front-end, a four-direction Vision Mamba (SSM) backbone, and a Global Statistical
Pooling head over higher-order moments. This is a *reproducible research scaffold*:
methods and code are complete and tested, but no experiment has been run on real data
yet — every number in `paper/` is a placeholder. Do not fabricate or "fill in" results;
they only come from actually running the pipeline on real data on a GPU.

Read `docs/METHODOLOGY.md` before making architectural changes — it is the spec the
code implements (Deliverable B research design + Deliverable C math), and it documents
*why* each design choice was made, including a table of specific bugs in an earlier
prototype that this codebase deliberately fixes (§1). Do not reintroduce those bugs
(e.g. random-init "SRM" filters, in-place `.data` mutation for the Bayar constraint,
two-direction scans mislabeled as four-direction, `random_split` over pooled cover+stego,
unseeded RNGs, non-deterministic eval crops, unnormalized higher-order moments).

## Commands

```bash
# Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# GPU fast path only (real training speed): pip install mamba-ssm causal-conv1d

# End-to-end plumbing check (no GPU, no dataset, ~1 min) — run after touching
# data/model/training/eval code to confirm the pipeline still wires together
python scripts/smoke_test.py

# Full test suite
pytest tests/ -q
# Single test file / test
pytest tests/test_bayar_constraint.py -q
pytest tests/test_moments.py::test_name -q

# Data prep guidance / verify a prepared cover+stego pair
python scripts/prepare_data.py
python scripts/prepare_data.py --check --cover /data/bossbase/cover --stego /data/bossbase/suniward_0.4

# Train
python scripts/train.py --config configs/default.yaml --output runs/suniward_0.4 \
    --set data.cover_dir=/data/bossbase/cover data.stego_dir=/data/bossbase/suniward_0.4

# Evaluate + figures (training saves checkpoints/best.pt and checkpoints/last.pt
# under the --output dir; cross-dataset eval = same command with a different
# --stego dir and --tag)
python scripts/evaluate.py --config configs/default.yaml --checkpoint runs/suniward_0.4/checkpoints/best.pt \
    --cover /data/bossbase/cover --stego /data/bossbase/suniward_0.4 --output runs/suniward_0.4 --tag test
python scripts/make_figures.py --run runs/suniward_0.4 --tag test

# Ablations + results table
COVER=/data/bossbase/cover STEGO=/data/bossbase/suniward_0.4 bash scripts/run_ablations.sh
python scripts/collect_results.py runs/ablations --out paper/tables/ablation.csv

# Paper (needs IEEEtran.cls/.bst, already vendored in paper/)
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`train.py` / `evaluate.py` both take `--set key.path=value` for ad-hoc config
overrides (dotted keys into the YAML, e.g. `model.pooling=gsp_var`) and `--device`
(defaults to `cuda` if available else `cpu`). Config files support a `base: other.yaml`
key to inherit and override another config (see `configs/ablation_*.yaml` for examples
inheriting `default.yaml`).

## Architecture

Data flows through four phases (`sigma/models/sigma_plus.py:SigmaPlus` wires them):

```
image (1×H×W, raw [0,255])
  → Phase 1  sigma/preprocessing/  SemanticSuppressor: fixed zero-sum SRM bank
             (srm_filters.py) concatenated with learned constrained Bayar conv
             (bayar_conv.py, constraint re-imposed every forward, no .data mutation)
  → Phase 2  sigma/models/backbone.py  MambaBackbone: stem conv → [VSSBlock →
             strided downsample] × num_stages, producing one multi-scale feature
             map per stage (stage_dims). Each VSSBlock (backbone.py) is
             x + SS2D(LN(x)); x + MLP(LN(x)); SS2D (ss2d.py) does a true
             four-direction cross-scan/cross-merge (row/col × fwd/rev), each
             direction driven by an S6 selective-scan core from
             ssm_backend.py — the fused `mamba_ssm` CUDA kernel when available,
             else a pure-PyTorch fallback with the identical recurrence (slow,
             used automatically on CPU/CI/no-mamba-ssm environments).
  → Phase 3  sigma/models/pooling.py  build_pool(cfg.model.pooling, stage_dims):
             per-channel population moments (variance/skewness/excess kurtosis,
             N-denominator, not N-1) per scale, signed-sqrt power-normalised,
             concatenated (or gated by a learned per-channel adaptive-fusion
             SE-network for `gsp_adaptive`). Ablation variants
             (gap|gsp_var|gsp_var_skew|gsp_full|gsp_adaptive) are one config
             field, not a code edit — pooling.out_dim(stage_dims) feeds the
             classifier's input size automatically, no hand-maintained magic
             constants.
  → Phase 4  LayerNorm(descriptor) → Linear → GELU → Dropout → Linear → single
             logit (BCEWithLogitsLoss target).
```

Key invariant: the classifier's input dim is always derived from
`backbone.stage_dims` + `pool.out_dim(...)`, never hardcoded — when changing `dim`,
`num_stages`, `widen`, or the pooling head, nothing downstream needs manual updates.

### Data pipeline (`sigma/data/`)

- `splits.py`: identity-aware splitting — a cover and *all* its stego variants
  (any algorithm/payload) share one split, to prevent cover/stego pair leakage across
  train/val/test. `assert_no_identity_overlap` should guard any new data-loading path;
  never use a plain random/index split over concatenated cover+stego lists.
- `dataset.py`: raw [0,255] intensities by default (`to_unit_range` must be explicit —
  rescaling changes SRM residual magnitudes implicitly); deterministic center-crop at
  eval time (random crop only at train time).
- `synthetic.py`: tiny synthetic cover/stego generator used only by
  `scripts/smoke_test.py` and tests — never a source of numbers for the paper.

### Config system (`sigma/utils/config.py`)

Minimal custom YAML config (no Hydra/OmegaConf). `Config` is a dict with dotted
attribute access (`cfg.model.dim`). A YAML file can set `base: <other.yaml>` to
deep-merge on top of another config — this is how `configs/ablation_*.yaml`,
`configs/scan_*.yaml`, `configs/no_*.yaml` stay a few lines by inheriting
`configs/default.yaml`. CLI `--set a.b.c=value` overrides are applied last, with
`ast.literal_eval` best-effort type coercion.

### Reproducibility requirements

Any new training/eval code path must go through `sigma/utils/seed.py` (central seeding)
and must not introduce non-determinism at eval time (e.g. random augmentation must be
train-only). This is enforced/checked by `scripts/smoke_test.py` and `tests/`.

## Environment / where things run

The project lives on a remote Linux workstation at `10.34.0.116`
(path `/mnt/sdaData/srf2/SIGMA_Plus_IEEE`) with an NVIDIA RTX 4500 Ada (24 GB,
driver CUDA 13.2). The local machine usually sees it through a GVFS SFTP mount
(`/run/user/1000/gvfs/sftp:host=10.34.0.116,...`), which is fine for editing but
much too slow for compute or bulk file transfer (large `pip install`/`scp`
through the mount can take many times longer than a direct `ssh`/`scp`) — run
training/tests on the remote via `ssh srf2@10.34.0.116` (key-based auth is set
up) using the conda env `/opt/miniconda3/envs/quantum_ai/bin/python`
(Python 3.12, user-site install since the env's site-packages isn't
group-writable — `pip install --user` or plain `pip install` both land there).
Note: outbound PyPI from that host is slow/flaky and often times out entirely;
when installing there, either use generous `pip install --timeout 120 --retries
20 ...`, or download wheels locally first (`pip download -d <dir> ...`) and
`scp` them over, then `pip install --no-index --find-links <dir> ...` — this is
far more reliable, but verify each transferred file's size matches the source
(`scp`/mount copies of huge wheels like torch have been observed to silently
truncate on this link; a truncated wheel fails install with
"Wheel ... is invalid").

There is no `nvcc`/CUDA toolkit on the remote host (only the driver), so
`mamba-ssm`/`causal-conv1d` can't be built from source there — you'd need a
prebuilt wheel matching the exact torch/CUDA/Python combo, or a toolkit
install. Without them the pure-PyTorch fallback scan is used automatically,
and it is genuinely slow: on this GPU a `dim=32, num_stages=4,
pooling=gsp_full` model's forward+backward took **~93s** at just a 64×64
input (vs. `configs/default.yaml`'s real 256×256 crop_size, which has 16×
the sequence length at stage 1) — confirms the docstrings' warnings; do not
attempt real training runs without the fused kernel.

Verified state (2026-07-02): all 20 unit tests and the full smoke test pass
both locally on CPU (torch 2.10) and on the remote GPU host (torch
2.7.1+cu126, CUDA available, fallback SSM); a small-scale forward/backward
pass on-GPU also produces finite gradients and well-scaled logits.

## Training/validation invariants

- `train_model(...)` accepts an `eval_dataset` argument: a deterministic
  (`train=False`) view of the same data used for the per-epoch validation loader.
  `scripts/train.py` always passes it. If you add a new training entry point, do
  the same — validating on the train-augmented dataset makes best-checkpoint
  selection and early stopping non-deterministic (this was a real bug, fixed and
  recorded as item 13 in METHODOLOGY.md §1).
- Best checkpoint is selected by validation `pe_min` (lower is better), saved to
  `<output>/checkpoints/best.pt`; `last.pt` is always overwritten per epoch.

## Known simplifications / open research to-dos

(from docs/REVIEWER_SIMULATION.md and code audit — decisions for the author,
not things to silently "fix")

- The SRM bank (`sigma/preprocessing/srm_filters.py`) is a documented
  representative subset (~22 distinct kernels, tiled by rotation to the requested
  count, so `num_srm: 30` contains some rotation-duplicates). The full
  Fridrich–Kodovsky 30-filter set can be dropped into `_RAW_KERNELS`/`_build_bank`
  without touching anything downstream.
- Training uses unpaired batches: a cover and its stego may appear in different
  batches with different crops. The steganalysis literature's "pair constraint"
  (cover + matched stego in the same batch, shared augmentation) typically speeds
  convergence — a candidate enhancement, would need a paired sampler + shared-crop
  dataset mode.
- What acceptance requires (per the reviewer simulation): payload sweep
  0.1–0.5 bpp on BOSSBase, SRNet + one recent baseline + an attention control,
  cross-dataset rows, multi-seed error bars, measured efficiency table.

## Working on this repo

- The paper (`paper/main.tex`) and code must stay in sync with `docs/METHODOLOGY.md`:
  if you change an equation, moment definition, ablation axis, or scan direction
  semantics in code, update the corresponding section of METHODOLOGY.md (and the paper
  if it cites the changed behavior).
- `docs/REVIEWER_SIMULATION.md` captures anticipated reviewer objections — check it
  before restructuring the experimental protocol or claims of novelty.
- Never write placeholder numbers into `paper/tables/` or `paper/main.tex` as if they
  were real results; only `scripts/collect_results.py` / run artifacts should populate
  them.
