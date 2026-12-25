#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCENE="${PLAYROOM_PATH:-/root/autodl-tmp/datasets/tandt_db/db/playroom}"
OUT="$ROOT/output/playroom/stage2/amdahl"
LOG="$ROOT/reproduction/stage2/logs/amdahl"
PATCH="$ROOT/reproduction/stage2/patches/train_backward_event_instrumentation.patch"
mkdir -p "$OUT" "$LOG"
[[ -d "$SCENE/images" && -f "$SCENE/sparse/0/cameras.bin" ]] || { echo "Invalid Playroom path: $SCENE" >&2; exit 2; }
PATCH_APPLIED_HERE=0
if grep -q 'profile_backward_events' "$ROOT/train.py"; then
  if ! git -C "$ROOT" diff -- train.py | cmp -s "$PATCH"; then
    echo "train.py has unrelated edits; refusing to alter profiling instrumentation" >&2
    exit 7
  fi
else
  git -C "$ROOT" apply --check "$PATCH"
  git -C "$ROOT" apply "$PATCH"
  PATCH_APPLIED_HERE=1
fi
cleanup() {
  if [[ "$PATCH_APPLIED_HERE" -eq 1 ]]; then git -C "$ROOT" apply -R "$PATCH"; fi
}
trap cleanup EXIT
snapshot() {
  local tag="$1"
  {
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,power.limit,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
    echo '--- compute processes ---'
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
  } > "$LOG/${tag}.txt" 2>&1
}
for spec in 'sw_s 2' 'baseline 0' 'sw_b 1'; do
  read -r method mode <<< "$spec"
  model="$OUT/$method"
  if [[ -s "$model/backward_timing.csv" ]]; then echo "Already profiled: $model"; continue; fi
  if [[ -e "$model" ]]; then echo "Refusing to overwrite partial profile output: $model" >&2; exit 3; fi
  mkdir -p "$model"
  snapshot "before_${method}"
  printf 'ARC_BACKWARD_EVENT_PROFILE=1 BW_IMPLEMENTATION=%s BALANCE_THRESHOLD=8 python train.py -s %s -m %s --iterations 7000 --test_iterations 7000 --save_iterations 7000 --eval --data_device cpu\n' \
    "$mode" "$SCENE" "$model" > "$LOG/command_${method}.txt"
  nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 1 \
    > "$LOG/gpu_${method}.csv" 2> "$LOG/nvidia_smi_${method}.err" &
  monitor=$!
  start_ns=$(date +%s%N)
  set +e
  (cd "$ROOT" && env ARC_BACKWARD_EVENT_PROFILE=1 BW_IMPLEMENTATION="$mode" BALANCE_THRESHOLD=8 PYTHONUNBUFFERED=1 \
    python train.py -s "$SCENE" -m "$model" --iterations 7000 --test_iterations 7000 \
      --save_iterations 7000 --eval --data_device cpu) > "$LOG/train_${method}.log" 2>&1
  status=$?
  set -e
  end_ns=$(date +%s%N)
  awk -v s="$start_ns" -v e="$end_ns" 'BEGIN { printf "%.6f\n", (e-s)/1000000000 }' > "$LOG/wall_${method}.txt"
  kill "$monitor" 2>/dev/null || true
  wait "$monitor" 2>/dev/null || true
  snapshot "after_${method}"
  if [[ "$status" -ne 0 || ! -s "$model/backward_timing.csv" ]]; then
    echo "Profile training failed for $method; retained $model and logs" >&2
    tail -80 "$LOG/train_${method}.log"
    exit "${status:-4}"
  fi
  marker=''
  case "$method" in
    baseline) marker='BW IMPLEMENTATION: ORIGINAL (no optimization)' ;;
    sw_b) marker='BW IMPLEMENTATION: BUTTERFLY (SW-B)' ;;
    sw_s) marker='BW IMPLEMENTATION: SERIALIZED (SW-S)' ;;
  esac
  grep -Fq "$marker" "$LOG/train_${method}.log" || { echo "Missing mode marker: $method" >&2; exit 5; }
  grep -Fq 'BALANCE_THRESHOLD: 8' "$LOG/train_${method}.log" || { echo "Missing threshold marker: $method" >&2; exit 6; }
  echo "Completed full-training backward event profile: $method"
done
