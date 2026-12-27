#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PLAYROOM_PATH="${PLAYROOM_PATH:-/root/autodl-tmp/datasets/tandt_db/db/playroom}"
ITERATIONS="${ITERATIONS:-7000}"
THRESHOLD="${BALANCE_THRESHOLD:-8}"
MODEL_ROOT="$ROOT/output/playroom"
LOG_ROOT="$ROOT/reproduction/logs"
mkdir -p "$MODEL_ROOT" "$LOG_ROOT"
monitor_pid=""
cleanup_monitor() {
  if [[ -n "$monitor_pid" ]]; then
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
    monitor_pid=""
  fi
}
trap cleanup_monitor EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
[[ -d "$PLAYROOM_PATH/images" && -f "$PLAYROOM_PATH/sparse/0/cameras.bin" ]] || { echo "Invalid Playroom dataset path: $PLAYROOM_PATH" >&2; exit 2; }
for spec in '0 baseline' '1 sw_b' '2 sw_s'; do
  read -r mode method <<< "$spec"
  model="$MODEL_ROOT/$method"
  final_ply="$model/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"
  log="$LOG_ROOT/train_${method}.log"
  samples="$LOG_ROOT/gpu_${method}.csv"
  wall="$LOG_ROOT/wall_${method}.txt"
  if [[ -f "$final_ply" ]]; then echo "Benchmark already complete: $method"; continue; fi
  if [[ -e "$model" ]]; then echo "Refusing to overwrite incomplete benchmark output: $model" >&2; exit 3; fi
  mkdir -p "$model"
  echo "Starting sequential benchmark: method=$method mode=$mode threshold=$THRESHOLD iterations=$ITERATIONS"
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > "$samples" 2> "$LOG_ROOT/nvidia_smi_${method}.err" &
  monitor_pid=$!
  start_ns=$(date +%s%N)
  set +e
  env BW_IMPLEMENTATION="$mode" BALANCE_THRESHOLD="$THRESHOLD" PYTHONUNBUFFERED=1 \
    python "$ROOT/train.py" -s "$PLAYROOM_PATH" -m "$model" --iterations "$ITERATIONS" \
      --test_iterations "$ITERATIONS" --save_iterations "$ITERATIONS" --eval --data_device cpu \
      > "$log" 2>&1
  status=$?
  set -e
  end_ns=$(date +%s%N)
  awk -v start="$start_ns" -v end="$end_ns" 'BEGIN { printf "%.6f\n", (end - start) / 1000000000 }' > "$wall"
  cleanup_monitor
  if [[ "$status" -ne 0 ]]; then tail -80 "$log"; exit "$status"; fi
  [[ -f "$final_ply" ]] || { echo "Training exited successfully but final model is missing: $final_ply" >&2; exit 4; }
  printf 'mode=%s\nmethod=%s\nthreshold=%s\niterations=%s\nscene=playroom\nmodel=%s\nsource=%s\nresolution=1264x832\ndata_device=cpu\nseed=0\n' \
    "$mode" "$method" "$THRESHOLD" "$ITERATIONS" "$model" "$PLAYROOM_PATH" > "$model/reproduction_run.txt"
done
python "$ROOT/reproduction/stage1/scripts/collect_results.py" --root "$ROOT" --iterations "$ITERATIONS" --threshold "$THRESHOLD"
