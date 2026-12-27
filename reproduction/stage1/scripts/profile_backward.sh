#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PLAYROOM_PATH="${PLAYROOM_PATH:-/root/autodl-tmp/datasets/tandt_db/db/playroom}"
PROFILE_ITERATIONS="${PROFILE_ITERATIONS:-7000}"
PROFILE_BACKWARDS="${PROFILE_BACKWARDS:-10}"
PROFILE_WARMUP_BACKWARDS="${PROFILE_WARMUP_BACKWARDS:-$((PROFILE_ITERATIONS - PROFILE_BACKWARDS))}"
PROFILE_ROOT="$ROOT/reproduction/results/profile_models_${PROFILE_ITERATIONS}"
mkdir -p "$PROFILE_ROOT" "$ROOT/reproduction/logs"
[[ -d "$PLAYROOM_PATH/images" && -f "$PLAYROOM_PATH/sparse/0/cameras.bin" ]] || { echo "Invalid Playroom dataset path: $PLAYROOM_PATH" >&2; exit 2; }
for spec in '0 baseline' '1 sw_b' '2 sw_s'; do
  read -r mode method <<< "$spec"
  model="$PROFILE_ROOT/$method"
  csv="$ROOT/reproduction/results/profile_backward_${method}_${PROFILE_ITERATIONS}.csv"
  if [[ -s "$csv" ]]; then echo "Profiler output already present: $csv"; continue; fi
  if [[ -e "$model" ]]; then echo "Refusing to overwrite incomplete profile model: $model" >&2; exit 3; fi
  mkdir -p "$model"
  BW_IMPLEMENTATION="$mode" BALANCE_THRESHOLD=8 PYTHONUNBUFFERED=1 \
    python "$ROOT/reproduction/stage1/scripts/profile_backward.py" \
      --profile-csv "$csv" --trace-dir "$ROOT/reproduction/results/profile_traces/${method}_${PROFILE_ITERATIONS}" \
      --warmup-backwards "$PROFILE_WARMUP_BACKWARDS" --profile-backwards "$PROFILE_BACKWARDS" \
      -s "$PLAYROOM_PATH" -m "$model" --iterations "$PROFILE_ITERATIONS" --test_iterations "$PROFILE_ITERATIONS" \
      --save_iterations "$PROFILE_ITERATIONS" --eval --data_device cpu \
      > "$ROOT/reproduction/logs/profile_${method}_${PROFILE_ITERATIONS}.log" 2>&1
  grep -q "BW IMPLEMENTATION:" "$ROOT/reproduction/logs/profile_${method}_${PROFILE_ITERATIONS}.log"
done
python "$ROOT/reproduction/stage1/scripts/collect_results.py" --root "$ROOT" --iterations "$PROFILE_ITERATIONS" --threshold "${BALANCE_THRESHOLD:-8}"
