#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STAGE="$ROOT/reproduction/stage2"
SCENE_PATH="${SCENE_PATH:-/root/autodl-tmp/datasets/tandt_db/db/drjohnson}"
MODEL_PATH="${MODEL_PATH:-$ROOT/output/drjohnson/stage2/baseline}"
SCENE_NAME=drjohnson
RAW="$STAGE/results/threshold_raw/$SCENE_NAME"
REF="$STAGE/results/gradient_refs"
LOG="$STAGE/logs/cross_scene/fixed_backward"
mkdir -p "$RAW" "$REF" "$LOG"
[[ -f "$MODEL_PATH/point_cloud/iteration_7000/point_cloud.ply" ]] || { echo "Missing common fixed DrJohnson PLY: $MODEL_PATH" >&2; exit 2; }
run_one() {
  local method="$1" mode="$2" rep="$3"
  local config="$RAW/$method/threshold_8/rep_$rep"
  if [[ -d "$config" ]]; then
    for done_file in "$config"/attempt_*/complete.txt; do
      if [[ -s "$done_file" ]]; then echo "Already complete: $method rep=$rep"; return; fi
    done
  fi
  local attempt=1 dir
  while :; do dir=$(printf '%s/attempt_%02d' "$config" "$attempt"); [[ -e "$dir" ]] || break; attempt=$((attempt+1)); done
  mkdir -p "$dir"
  local latency="$dir/latency.csv" kernel="$dir/kernel.csv" gradient="$dir/gradient.csv" stem="${method}_r${rep}_a${attempt}"
  printf 'BW_IMPLEMENTATION=%s BALANCE_THRESHOLD=8 fixed_backward_benchmark.py --scene-name drjohnson --rep %s --view-count 5 --warmup 20 --measure 50 --iteration 7000 -s %s -m %s --eval --data_device cpu\n' \
    "$mode" "$rep" "$SCENE_PATH" "$MODEL_PATH" > "$dir/command.txt"
  nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 1 > "$dir/gpu_samples.csv" 2> "$dir/nvidia_smi.err" &
  local monitor=$! start_ns end_ns status
  start_ns=$(date +%s%N)
  set +e
  (cd "$ROOT" && env BW_IMPLEMENTATION="$mode" BALANCE_THRESHOLD=8 PYTHONUNBUFFERED=1 \
    python reproduction/stage2/scripts/fixed_backward_benchmark.py --scene-name drjohnson \
    --iteration 7000 --rep "$rep" --view-count 5 --warmup 20 --measure 50 \
    -s "$SCENE_PATH" -m "$MODEL_PATH" --eval --data_device cpu \
    --reference-dir "$REF" --latency-csv "$latency" --kernel-csv "$kernel" --gradient-csv "$gradient") \
    > "$dir/run.log" 2>&1
  status=$?
  set -e
  end_ns=$(date +%s%N)
  awk -v s="$start_ns" -v e="$end_ns" 'BEGIN { printf "%.6f\n", (e-s)/1000000000 }' > "$dir/wall_time_s.txt"
  kill "$monitor" 2>/dev/null || true
  wait "$monitor" 2>/dev/null || true
  printf 'exit_status=%s\nmethod=%s\nmode=%s\nthreshold=8\nrep=%s\n' "$status" "$method" "$mode" "$rep" > "$dir/status.txt"
  [[ "$status" -eq 0 && -s "$latency" && -s "$kernel" && -s "$gradient" ]] || { tail -80 "$dir/run.log"; exit "${status:-4}"; }
  case "$method" in
    baseline) marker='BW IMPLEMENTATION: ORIGINAL (no optimization)' ;;
    sw_b) marker='BW IMPLEMENTATION: BUTTERFLY (SW-B)' ;;
    sw_s) marker='BW IMPLEMENTATION: SERIALIZED (SW-S)' ;;
  esac
  grep -Fq "$marker" "$dir/run.log" || { echo "Mode marker missing in $dir/run.log" >&2; exit 5; }
  grep -Fq 'BALANCE_THRESHOLD: 8' "$dir/run.log" || { echo "Threshold marker missing in $dir/run.log" >&2; exit 6; }
  touch "$dir/complete.txt"
  echo "Completed DrJohnson fixed backward: $stem"
}
for spec in 'r1 baseline 0' 'r1 sw_b 1' 'r1 sw_s 2' 'r2 sw_s 2' 'r2 baseline 0' 'r2 sw_b 1' 'r3 sw_b 1' 'r3 sw_s 2' 'r3 baseline 0'; do
  read -r rep method mode <<< "$spec"
  run_one "$method" "$mode" "${rep#r}"
done
python "$STAGE/scripts/collect_cross_scene_kernel.py" --stage-root "$STAGE" --scene drjohnson
