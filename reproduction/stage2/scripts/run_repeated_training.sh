#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCENE="${PLAYROOM_PATH:-/root/autodl-tmp/datasets/tandt_db/db/playroom}"
OUT_BASE="$ROOT/output/playroom/stage2/repeats"
LOG_BASE="$ROOT/reproduction/stage2/logs/repeats"
ITERATIONS=7000
THRESHOLD=8
mkdir -p "$OUT_BASE" "$LOG_BASE"
[[ -d "$SCENE/images" && -f "$SCENE/sparse/0/cameras.bin" ]] || { echo "Invalid Playroom path: $SCENE" >&2; exit 2; }

snapshot() {
  local tag="$1"
  {
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    echo '--- gpu telemetry ---'
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,power.limit,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
    echo '--- compute processes ---'
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    echo '--- full nvidia-smi ---'
    nvidia-smi
  } > "$LOG_BASE/${tag}.txt" 2>&1
}
run_one() {
  local run_id="$1" method="$2" mode="$3"
  local model="$OUT_BASE/$run_id/$method"
  local final_ply="$model/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"
  local stem="${run_id}_${method}"
  local log="$LOG_BASE/train_${stem}.log"
  local samples="$LOG_BASE/gpu_${stem}.csv"
  local wall="$LOG_BASE/wall_${stem}.txt"
  local cmdfile="$LOG_BASE/command_${stem}.txt"
  if [[ -f "$final_ply" ]]; then
    echo "Already trained, leaving intact: $model"
    return
  fi
  if [[ -e "$model" ]]; then echo "Refusing to overwrite partial model: $model" >&2; exit 3; fi
  mkdir -p "$model"
  snapshot "before_${stem}"
  {
    printf 'cd %q\n' "$ROOT"
    printf 'BW_IMPLEMENTATION=%q BALANCE_THRESHOLD=%q PYTHONUNBUFFERED=1 python train.py -s %q -m %q --iterations %q --test_iterations %q --save_iterations %q --eval --data_device cpu\n' \
      "$mode" "$THRESHOLD" "$SCENE" "$model" "$ITERATIONS" "$ITERATIONS" "$ITERATIONS"
    printf 'Seed source: utils.general_utils.safe_state hard-codes Python, NumPy and Torch seed 0.\n'
  } > "$cmdfile"
  echo "Starting $stem (mode=$mode threshold=$THRESHOLD seed=0)"
  nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 1 > "$samples" 2> "$LOG_BASE/nvidia_smi_${stem}.err" &
  local monitor_pid=$!
  local start_ns end_ns status
  start_ns=$(date +%s%N)
  set +e
  (cd "$ROOT" && env BW_IMPLEMENTATION="$mode" BALANCE_THRESHOLD="$THRESHOLD" PYTHONUNBUFFERED=1 \
      python train.py -s "$SCENE" -m "$model" --iterations "$ITERATIONS" \
      --test_iterations "$ITERATIONS" --save_iterations "$ITERATIONS" --eval --data_device cpu) \
      > "$log" 2>&1
  status=$?
  set -e
  end_ns=$(date +%s%N)
  awk -v start="$start_ns" -v end="$end_ns" 'BEGIN { printf "%.6f\n", (end-start)/1000000000 }' > "$wall"
  kill "$monitor_pid" 2>/dev/null || true
  wait "$monitor_pid" 2>/dev/null || true
  snapshot "after_${stem}"
  if [[ "$status" -ne 0 || ! -f "$final_ply" ]]; then
    echo "Training failed for $stem (status=$status); retained log and output: $model" >&2
    tail -80 "$log"
    exit "${status:-4}"
  fi
  printf 'run_id=%s\nmode=%s\nmethod=%s\nthreshold=%s\niterations=%s\nscene=playroom\nmodel=%s\nsource=%s\nresolution=1264x832\ndata_device=cpu\nseed=0\n' \
    "$run_id" "$mode" "$method" "$THRESHOLD" "$ITERATIONS" "$model" "$SCENE" > "$model/reproduction_run.txt"
}

# Rotate order across rounds to spread run position across the three methods.
for spec in 'r2 baseline 0' 'r2 sw_b 1' 'r2 sw_s 2' 'r3 sw_s 2' 'r3 baseline 0' 'r3 sw_b 1'; do
  read -r run_id method mode <<< "$spec"
  run_one "$run_id" "$method" "$mode"
done
