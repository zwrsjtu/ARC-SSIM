#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCENE="${DRJOHNSON_PATH:-/root/autodl-tmp/datasets/tandt_db/db/drjohnson}"
MODEL_ROOT="$ROOT/output/drjohnson/stage2"
LOG_ROOT="$ROOT/reproduction/stage2/logs/cross_scene"
ITERATIONS=7000
THRESHOLD=8
mkdir -p "$MODEL_ROOT" "$LOG_ROOT"
[[ -d "$SCENE/images" && -f "$SCENE/sparse/0/cameras.bin" ]] || { echo "Invalid DrJohnson path: $SCENE" >&2; exit 2; }
snapshot() {
  local tag="$1"
  {
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    echo '--- GPU telemetry ---'
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,power.limit,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
    echo '--- compute processes ---'
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
  } > "$LOG_ROOT/${tag}.txt" 2>&1
}
# Rotate away from the Playroom repetition order; pre-run telemetry is saved for each mode.
for spec in 'sw_s 2' 'baseline 0' 'sw_b 1'; do
  read -r method mode <<< "$spec"
  model="$MODEL_ROOT/$method"
  final_ply="$model/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"
  stem="${method}"
  if [[ -f "$final_ply" ]]; then
    existing_log="$LOG_ROOT/train_${stem}.log"
    case "$method" in
      baseline) marker='BW IMPLEMENTATION: ORIGINAL (no optimization)' ;;
      sw_b) marker='BW IMPLEMENTATION: BUTTERFLY (SW-B)' ;;
      sw_s) marker='BW IMPLEMENTATION: SERIALIZED (SW-S)' ;;
    esac
    [[ -s "$existing_log" ]] && grep -Fq "$marker" "$existing_log" && grep -Fq 'BALANCE_THRESHOLD: 8' "$existing_log" || {
      echo "Existing model lacks a verifiable matching mode/threshold log: $model" >&2; exit 3;
    }
    echo "Already complete and mode-verified, leaving intact: $model"
    continue
  fi
  if [[ -e "$model" ]]; then echo "Refusing to overwrite incomplete model: $model" >&2; exit 3; fi
  mkdir -p "$model"
  snapshot "before_${stem}"
  printf 'cd %q\nBW_IMPLEMENTATION=%q BALANCE_THRESHOLD=%q PYTHONUNBUFFERED=1 python train.py -s %q -m %q --iterations 7000 --test_iterations 7000 --save_iterations 7000 --eval --data_device cpu\nSeed source: utils.general_utils.safe_state hard-codes seed 0.\n' \
    "$ROOT" "$mode" "$THRESHOLD" "$SCENE" "$model" > "$LOG_ROOT/command_${stem}.txt"
  nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 1 \
    > "$LOG_ROOT/gpu_${stem}.csv" 2> "$LOG_ROOT/nvidia_smi_${stem}.err" &
  monitor=$!
  start_ns=$(date +%s%N)
  set +e
  (cd "$ROOT" && env BW_IMPLEMENTATION="$mode" BALANCE_THRESHOLD="$THRESHOLD" PYTHONUNBUFFERED=1 \
    python train.py -s "$SCENE" -m "$model" --iterations "$ITERATIONS" \
      --test_iterations "$ITERATIONS" --save_iterations "$ITERATIONS" --eval --data_device cpu) \
      > "$LOG_ROOT/train_${stem}.log" 2>&1
  status=$?
  set -e
  end_ns=$(date +%s%N)
  awk -v start="$start_ns" -v end="$end_ns" 'BEGIN { printf "%.6f\n", (end-start)/1000000000 }' > "$LOG_ROOT/wall_${stem}.txt"
  kill "$monitor" 2>/dev/null || true
  wait "$monitor" 2>/dev/null || true
  snapshot "after_${stem}"
  if [[ "$status" -ne 0 || ! -f "$final_ply" ]]; then tail -80 "$LOG_ROOT/train_${stem}.log"; exit "${status:-4}"; fi
  case "$method" in
    baseline) marker='BW IMPLEMENTATION: ORIGINAL (no optimization)' ;;
    sw_b) marker='BW IMPLEMENTATION: BUTTERFLY (SW-B)' ;;
    sw_s) marker='BW IMPLEMENTATION: SERIALIZED (SW-S)' ;;
  esac
  grep -Fq "$marker" "$LOG_ROOT/train_${stem}.log" || { echo "Mode marker missing for $method" >&2; exit 5; }
  grep -Fq 'BALANCE_THRESHOLD: 8' "$LOG_ROOT/train_${stem}.log" || { echo "Threshold marker missing for $method" >&2; exit 6; }
  printf 'run_id=stage2\nmode=%s\nmethod=%s\nthreshold=%s\niterations=%s\nscene=drjohnson\nmodel=%s\nsource=%s\ndata_device=cpu\nseed=0\nresolution=default (-1; source camera resolution rules)\n' \
    "$mode" "$method" "$THRESHOLD" "$ITERATIONS" "$model" "$SCENE" > "$model/reproduction_run.txt"
done
