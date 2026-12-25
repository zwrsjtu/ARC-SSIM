#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCENE_PATH="${SCENE_PATH:-/root/autodl-tmp/datasets/tandt_db/db/playroom}"
MODEL_PATH="${MODEL_PATH:-$ROOT/output/playroom/baseline}"
SCENE_NAME="${SCENE_NAME:-playroom}"
ITERATION=7000
WARMUP="${WARMUP:-20}"
MEASURE="${MEASURE:-50}"
VIEW_COUNT="${VIEW_COUNT:-5}"
STAGE="$ROOT/reproduction/stage2"
RAW="$STAGE/results/threshold_raw/$SCENE_NAME"
REF="$STAGE/results/gradient_refs"
LOG="$STAGE/logs/threshold"
mkdir -p "$RAW" "$REF" "$LOG"
[[ -d "$SCENE_PATH/images" && -f "$SCENE_PATH/sparse/0/cameras.bin" ]] || { echo "Invalid source scene: $SCENE_PATH" >&2; exit 2; }
[[ -f "$MODEL_PATH/point_cloud/iteration_${ITERATION}/point_cloud.ply" ]] || { echo "Missing fixed model: $MODEL_PATH" >&2; exit 3; }

snapshot() {
  local tag="$1"
  {
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    echo '--- GPU telemetry ---'
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,power.limit,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
    echo '--- compute processes ---'
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
  } > "$LOG/${tag}.txt" 2>&1
}
run_one() {
  local method="$1" mode="$2" threshold="$3" rep="$4"
  local threshold_tag="$threshold"
  [[ "$method" == baseline ]] && threshold_tag=na
  local config="$RAW/$method/threshold_${threshold_tag}/rep_${rep}"
  local done_file=""
  if [[ -d "$config" ]]; then
    for done_file in "$config"/attempt_*/complete.txt; do
      if [[ -s "$done_file" ]]; then echo "Already complete: $config"; return; fi
    done
  else
    mkdir -p "$config"
  fi
  local attempt=1 attempt_dir
  while :; do
    attempt_dir=$(printf '%s/attempt_%02d' "$config" "$attempt")
    [[ -e "$attempt_dir" ]] || break
    attempt=$((attempt+1))
  done
  mkdir -p "$attempt_dir"
  local pre="${SCENE_NAME}_${method}_t${threshold_tag}_r${rep}_a${attempt}_before"
  local stem="${SCENE_NAME}_${method}_t${threshold_tag}_r${rep}_a${attempt}"
  local log="$attempt_dir/run.log"
  local latency="$attempt_dir/latency.csv"
  local kernel="$attempt_dir/kernel.csv"
  local gradient="$attempt_dir/gradient.csv"
  snapshot "$pre"
  {
    printf 'BW_IMPLEMENTATION=%q BALANCE_THRESHOLD=%q python reproduction/stage2/scripts/fixed_backward_benchmark.py' "$mode" "$threshold"
    printf ' --scene-name %q --iteration %q --rep %q --view-count %q --warmup %q --measure %q' "$SCENE_NAME" "$ITERATION" "$rep" "$VIEW_COUNT" "$WARMUP" "$MEASURE"
    printf ' -s %q -m %q --eval --data_device cpu --reference-dir %q --latency-csv %q --kernel-csv %q --gradient-csv %q\n' \
      "$SCENE_PATH" "$MODEL_PATH" "$REF" "$latency" "$kernel" "$gradient"
  } > "$attempt_dir/command.txt"
  nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 1 \
    > "$attempt_dir/gpu_samples.csv" 2> "$attempt_dir/nvidia_smi.err" &
  local monitor=$! status
  local start_ns end_ns
  start_ns=$(date +%s%N)
  set +e
  (cd "$ROOT" && env BW_IMPLEMENTATION="$mode" BALANCE_THRESHOLD="$threshold" PYTHONUNBUFFERED=1 \
    python reproduction/stage2/scripts/fixed_backward_benchmark.py \
    --scene-name "$SCENE_NAME" --iteration "$ITERATION" --rep "$rep" --view-count "$VIEW_COUNT" \
    --warmup "$WARMUP" --measure "$MEASURE" -s "$SCENE_PATH" -m "$MODEL_PATH" \
    --eval --data_device cpu --reference-dir "$REF" --latency-csv "$latency" \
    --kernel-csv "$kernel" --gradient-csv "$gradient") > "$log" 2>&1
  status=$?
  set -e
  end_ns=$(date +%s%N)
  awk -v start="$start_ns" -v end="$end_ns" 'BEGIN { printf "%.6f\n", (end-start)/1000000000 }' > "$attempt_dir/wall_time_s.txt"
  kill "$monitor" 2>/dev/null || true
  wait "$monitor" 2>/dev/null || true
  snapshot "${stem}_after"
  printf 'exit_status=%s\nmethod=%s\nmode=%s\nthreshold=%s\nrep=%s\n' "$status" "$method" "$mode" "$threshold" "$rep" > "$attempt_dir/status.txt"
  if [[ "$status" -ne 0 ]]; then
    echo "Failed $stem, preserved at $attempt_dir" >&2
    tail -80 "$log"
    exit "$status"
  fi
  [[ -s "$latency" && -s "$kernel" && -s "$gradient" ]] || { echo "Missing outputs for $stem" >&2; exit 4; }
  case "$method" in
    baseline) marker='BW IMPLEMENTATION: ORIGINAL (no optimization)' ;;
    sw_b) marker='BW IMPLEMENTATION: BUTTERFLY (SW-B)' ;;
    sw_s) marker='BW IMPLEMENTATION: SERIALIZED (SW-S)' ;;
  esac
  grep -Fq "$marker" "$log" || { echo "Mode marker missing in $log" >&2; exit 5; }
  grep -Fq 'BALANCE_THRESHOLD: '"$threshold" "$log" || { echo "Threshold marker missing in $log" >&2; exit 6; }
  touch "$attempt_dir/complete.txt"
  echo "Completed $stem"
}

thresholds=(0 4 8 12 16 20 24 28 32)
# Rotate and reverse method/threshold order to reduce systematic ordering bias.
run_one baseline 0 8 1
for t in "${thresholds[@]}"; do run_one sw_b 1 "$t" 1; run_one sw_s 2 "$t" 1; done
for t in 32 28 24 20 16 12 8 4 0; do run_one sw_s 2 "$t" 2; run_one sw_b 1 "$t" 2; done
run_one baseline 0 8 2
for t in 12 24 4 20 0 28 16 32 8; do run_one sw_b 1 "$t" 3; run_one sw_s 2 "$t" 3; done
run_one baseline 0 8 3
python "$STAGE/scripts/collect_threshold_results.py" --stage-root "$STAGE" --scene "$SCENE_NAME"
python "$STAGE/scripts/plot_threshold_results.py" --stage-root "$STAGE" --scene "$SCENE_NAME"
