#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCENE_PATH="${SCENE_PATH:?Set SCENE_PATH to a COLMAP scene}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a saved point-cloud model}"
SCENE_NAME="${SCENE_NAME:-playroom}"
ITERATION="${ITERATION:-7000}"
WARMUP="${WARMUP:-20}"
MEASURE="${MEASURE:-50}"
VIEW_COUNT="${VIEW_COUNT:-5}"
RUN_ROOT="${RUN_ROOT:-$ROOT/output/threshold_sweep/${SCENE_NAME}_$(date -u +%Y%m%dT%H%M%SZ)}"
RAW="$RUN_ROOT/results/threshold_raw/$SCENE_NAME"
REF="$RUN_ROOT/results/gradient_refs"
LOG="$RUN_ROOT/logs"

[[ -d "$SCENE_PATH/images" && -f "$SCENE_PATH/sparse/0/cameras.bin" ]] || { echo "Invalid scene: $SCENE_PATH" >&2; exit 2; }
[[ -f "$MODEL_PATH/point_cloud/iteration_${ITERATION}/point_cloud.ply" ]] || { echo "Missing model: $MODEL_PATH" >&2; exit 3; }
[[ ! -e "$RUN_ROOT" ]] || { echo "Refusing to reuse existing run root: $RUN_ROOT" >&2; exit 4; }
mkdir -p "$RAW" "$REF" "$LOG"

snapshot() {
  local tag="$1"
  {
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,memory.used,memory.total,utilization.gpu --format=csv
    echo '--- compute processes ---'
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
  } > "$LOG/${tag}.txt" 2>&1
}

run_one() {
  local method="$1" mode="$2" threshold="$3" rep="$4"
  local tag="$threshold"
  [[ "$method" == baseline ]] && tag=na
  local dir="$RAW/$method/threshold_${tag}/rep_${rep}/attempt_01"
  mkdir -p "$dir"
  local latency="$dir/latency.csv" kernel="$dir/kernel.csv" gradient="$dir/gradient.csv"
  local before="${SCENE_NAME}_${method}_t${tag}_r${rep}_before"
  snapshot "$before"
  printf 'BW_IMPLEMENTATION=%s BALANCE_THRESHOLD=%s python fixed_backward_benchmark.py --scene-name %q --iteration %s --rep %s --view-count %s --warmup %s --measure %s -s %q -m %q --eval --data_device cpu --reference-dir %q --latency-csv %q --kernel-csv %q --gradient-csv %q\n' \
    "$mode" "$threshold" "$SCENE_NAME" "$ITERATION" "$rep" "$VIEW_COUNT" "$WARMUP" "$MEASURE" "$SCENE_PATH" "$MODEL_PATH" "$REF" "$latency" "$kernel" "$gradient" > "$dir/command.txt"
  local start end status
  start="$(date +%s%N)"
  set +e
  (cd "$ROOT" && env BW_IMPLEMENTATION="$mode" BALANCE_THRESHOLD="$threshold" PYTHONUNBUFFERED=1 \
    python reproduction/stage2/scripts/fixed_backward_benchmark.py \
    --scene-name "$SCENE_NAME" --iteration "$ITERATION" --rep "$rep" --view-count "$VIEW_COUNT" \
    --warmup "$WARMUP" --measure "$MEASURE" -s "$SCENE_PATH" -m "$MODEL_PATH" --eval --data_device cpu \
    --reference-dir "$REF" --latency-csv "$latency" --kernel-csv "$kernel" --gradient-csv "$gradient") \
    > "$dir/run.log" 2>&1
  status=$?
  set -e
  end="$(date +%s%N)"
  python - "$start" "$end" "$status" > "$dir/status.txt" <<'PY'
import sys
a,b,rc=map(int,sys.argv[1:])
print(f'wall_time_s={(b-a)/1e9:.9f}')
print(f'exit_status={rc}')
PY
  if [[ "$status" -ne 0 ]]; then echo "Failed; retained at $dir" >&2; tail -80 "$dir/run.log"; exit "$status"; fi
  [[ -s "$latency" && -s "$kernel" && -s "$gradient" ]] || { echo "Missing result CSV under $dir" >&2; exit 5; }
  touch "$dir/complete.txt"
}

thresholds=(0 4 8 12 16 20 24 28 32)
run_one baseline 0 8 1
for threshold in "${thresholds[@]}"; do run_one sw_b 1 "$threshold" 1; run_one sw_s 2 "$threshold" 1; done
for threshold in 32 28 24 20 16 12 8 4 0; do run_one sw_s 2 "$threshold" 2; run_one sw_b 1 "$threshold" 2; done
run_one baseline 0 8 2
for threshold in 12 24 4 20 0 28 16 32 8; do run_one sw_b 1 "$threshold" 3; run_one sw_s 2 "$threshold" 3; done
run_one baseline 0 8 3

python "$ROOT/reproduction/stage2/scripts/collect_threshold_results.py" --stage-root "$RUN_ROOT" --scene "$SCENE_NAME"
python "$ROOT/reproduction/stage2/scripts/plot_threshold_results.py" --stage-root "$RUN_ROOT" --scene "$SCENE_NAME"
echo "Threshold results: $RUN_ROOT/results/threshold_ablation.csv"
