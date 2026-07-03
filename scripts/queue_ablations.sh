#!/usr/bin/env bash
# Queue the SIGMA+ ablations to run AFTER the main S-UNIWARD 0.4 run, but only if
# that run actually learned (best val P_E below threshold) — otherwise ablating a
# broken baseline wastes GPU. Runs each config on the same data, sequentially.
#
# Usage: bash scripts/queue_ablations.sh <main_run_dir> [pe_gate]
set -u
PY=/opt/miniconda3/envs/quantum_ai/bin/python
ROOT=/mnt/sdaData/srf2/SIGMA_Plus_IEEE
COVER=/mnt/sdaData/srf2/datasets/boss256_git
STEGO=/mnt/sdaData/srf2/datasets/stego_suniward_0.4
MAIN=${1:-$ROOT/runs/suniward_0.4_pairfix}
PE_GATE=${2:-0.45}                 # require best val P_E < this (=> AUC clearly > 0.5)
EPOCHS=30
cd "$ROOT" || exit 1

echo "[queue] waiting for main run summary: $MAIN/train_summary.json"
while [ ! -f "$MAIN/train_summary.json" ]; do sleep 120; done
sleep 10

BEST_PE=$($PY -c "import json,sys;print(json.load(open('$MAIN/train_summary.json'))['best_val_pe'])" 2>/dev/null)
echo "[queue] main run best_val_pe=$BEST_PE (gate < $PE_GATE)"
awk "BEGIN{exit !($BEST_PE < $PE_GATE)}" || {
  echo "[queue] main run did NOT clear the gate; skipping ablations. Investigate the recipe first."
  exit 2
}
echo "[queue] gate cleared — running ablations."
mkdir -p runs/ablations

# name -> config, priority order (most informative first).
CONFIGS="no_amplifier no_pair ablation_full ablation_gap scan_two_dir"
for name in $CONFIGS; do
  OUT="runs/ablations/$name"
  echo "[queue] === $name -> $OUT ($(date)) ==="
  $PY scripts/train.py --config configs/$name.yaml --output "$OUT" \
      --set data.cover_dir=$COVER data.stego_dir=$STEGO \
            train.lr=2.0e-4 train.batch_size=12 train.accum_steps=2 train.epochs=$EPOCHS \
      > "$OUT.log" 2>&1
  echo "[queue] done $name (exit $?)"
done
echo "[queue] all ablations complete ($(date))"
