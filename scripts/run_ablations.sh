#!/usr/bin/env bash
# Reproduce the SIGMA+ ablation study.
#
# Trains every ablation variant on the SAME cover/stego pair and writes each
# run under runs/ablations/<name>/. After all runs finish, collect the test
# metrics into a single CSV for the paper's ablation table/figure:
#
#     python scripts/collect_results.py runs/ablations --out paper/tables/ablation.csv
#
# Usage:
#     COVER=/data/bossbase/cover STEGO=/data/bossbase/suniward_0.4 \
#         bash scripts/run_ablations.sh
#
# Override EPOCHS/DEVICE via environment if desired.
set -euo pipefail

COVER="${COVER:?set COVER=/path/to/cover}"
STEGO="${STEGO:?set STEGO=/path/to/stego}"
EPOCHS="${EPOCHS:-50}"
DEVICE="${DEVICE:-cuda}"
OUTROOT="${OUTROOT:-runs/ablations}"

# Pooling ablation (GAP -> variance -> +skew -> full -> adaptive) and the
# scan-direction and front-end component ablations.
CONFIGS=(
  "ablation_gap"
  "ablation_var"
  "ablation_var_skew"
  "ablation_full"
  "ablation_adaptive"
  "scan_two_dir"
  "scan_four_dir"
  "no_srm"
  "no_bayar"
)

for name in "${CONFIGS[@]}"; do
  echo "=================================================================="
  echo ">>> Ablation: ${name}"
  echo "=================================================================="
  python scripts/train.py \
    --config "configs/${name}.yaml" \
    --output "${OUTROOT}/${name}" \
    --device "${DEVICE}" \
    --set "data.cover_dir=${COVER}" "data.stego_dir=${STEGO}" "train.epochs=${EPOCHS}"
done

echo "All ablations complete. Collect with scripts/collect_results.py"
