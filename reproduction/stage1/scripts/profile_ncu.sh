#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PLAYROOM_PATH="${PLAYROOM_PATH:-/root/autodl-tmp/datasets/tandt_db/db/playroom}"
ENV_PREFIX="${ENV_PREFIX:-/root/autodl-tmp/arc_repro}"
set +u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate "$ENV_PREFIX"
set -u
mkdir -p "$ROOT/reproduction/results/ncu_models" "$ROOT/reproduction/logs/ncu_reports" "$ROOT/reproduction/logs"
NCU_BIN="${NCU_BIN:-}"
if [[ -z "$NCU_BIN" ]]; then
  for candidate in "$ENV_PREFIX"/nsight-compute/*/ncu; do
    if [[ -x "$candidate" ]]; then NCU_BIN="$candidate"; fi
  done
fi
if [[ -z "$NCU_BIN" ]] && command -v ncu >/dev/null 2>&1; then NCU_BIN="$(command -v ncu)"; fi
if [[ -z "$NCU_BIN" || ! -x "$NCU_BIN" ]]; then
  echo "Nsight Compute (ncu) is unavailable in the environment." | tee "$ROOT/reproduction/logs/ncu_status.txt"
  exit 0
fi
[[ -d "$PLAYROOM_PATH/images" && -f "$PLAYROOM_PATH/sparse/0/cameras.bin" ]] || { echo "Invalid Playroom dataset path: $PLAYROOM_PATH" >&2; exit 2; }
if ! "$NCU_BIN" --version > "$ROOT/reproduction/logs/ncu_version.txt" 2>&1; then
  echo "Nsight Compute is installed but its CLI cannot run; see ncu_version.txt." | tee "$ROOT/reproduction/logs/ncu_status.txt"
  exit 0
fi
for spec in '0 baseline renderCUDABW_original' '1 sw_b renderCUDABW_butterfly' '2 sw_s renderCUDABW_serialized'; do
  read -r mode method kernel <<< "$spec"
  model="$ROOT/reproduction/results/ncu_models/$method"
  report="$ROOT/reproduction/logs/ncu_reports/ncu_$method"
  status_file="$ROOT/reproduction/logs/ncu_${method}_status.txt"
  if [[ -s "$report.ncu-rep" || -s "$report.log" ]]; then echo "NCU output already present: $report"; continue; fi
  if [[ -e "$model" ]]; then echo "Refusing to overwrite partial NCU model: $model" >&2; exit 3; fi
  mkdir -p "$model"
  set +e
  BW_IMPLEMENTATION="$mode" BALANCE_THRESHOLD=8 PYTHONUNBUFFERED=1 \
    "$NCU_BIN" --target-processes all --kernel-name "regex:${kernel}" --launch-count 1 \
      --set basic --section WarpStateStats --section MemoryWorkloadAnalysis \
      --section InstructionStats --section SpeedOfLight --csv \
      --log-file "$report.log" --export "$report" \
      python "$ROOT/train.py" -s "$PLAYROOM_PATH" -m "$model" --iterations 10 \
        --test_iterations 10 --save_iterations 10 --eval --data_device cpu \
      > "$ROOT/reproduction/logs/ncu_${method}.log" 2>&1
  status=$?
  set -e
  printf 'exit_status=%s\nmode=%s\nthreshold=8\nkernel=%s\n' "$status" "$mode" "$kernel" > "$status_file"
  if [[ "$status" -ne 0 ]]; then
    echo "Nsight Compute failed for $method (status $status); see its log. Continuing with remaining modes."
  fi
done
