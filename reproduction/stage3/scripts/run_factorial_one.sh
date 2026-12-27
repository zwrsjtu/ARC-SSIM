#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "usage: $0 GROUP [RUN_ID] [ITERATIONS]" >&2
  echo "GROUP: A=baseline/torch, B=sw-b/torch, C=baseline/fused, D=sw-b/fused" >&2
  exit 2
fi

GROUP="$1"
RUN_ID="${2:-run1}"
ITERATIONS="${3:-7000}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCENE="${PLAYROOM_PATH:?Set PLAYROOM_PATH to the extracted Playroom scene}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/output/stage3/factorial}"
LOG_ROOT="${LOG_ROOT:-$ROOT/output/stage3/logs}"
THRESHOLD="${BALANCE_THRESHOLD:-8}"

case "$GROUP" in
  A) ARC_MODE=0; SSIM_BACKEND=torch ;;
  B) ARC_MODE=1; SSIM_BACKEND=torch ;;
  C) ARC_MODE=0; SSIM_BACKEND=fused ;;
  D) ARC_MODE=1; SSIM_BACKEND=fused ;;
  *) echo "Unsupported group: $GROUP" >&2; exit 2 ;;
esac

[[ -f "$SCENE/sparse/0/cameras.bin" ]] || { echo "Missing COLMAP scene: $SCENE" >&2; exit 2; }
MODEL="$OUTPUT_ROOT/${GROUP}_${RUN_ID}"
LOG="$LOG_ROOT/${GROUP}_${RUN_ID}.log"
GPU_SAMPLES="$LOG_ROOT/${GROUP}_${RUN_ID}_gpu_samples.csv"
TIMING="$LOG_ROOT/${GROUP}_${RUN_ID}_wall_time.txt"
BEFORE="$LOG_ROOT/${GROUP}_${RUN_ID}_gpu_before.txt"
AFTER="$LOG_ROOT/${GROUP}_${RUN_ID}_gpu_after.txt"
for path in "$MODEL" "$LOG" "$GPU_SAMPLES" "$TIMING" "$BEFORE" "$AFTER"; do
  if [[ -e "$path" || -L "$path" ]]; then
    echo "Refusing to overwrite existing run artifact: $path" >&2
    exit 3
  fi
done
mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"
export BW_IMPLEMENTATION="$ARC_MODE"
export BALANCE_THRESHOLD="$THRESHOLD"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
export PYTHONUNBUFFERED=1

{
  date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
  nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,memory.used,memory.total,utilization.gpu --format=csv
  echo '--- compute processes ---'
  nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
} > "$BEFORE" 2>&1
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 1 > "$GPU_SAMPLES" 2>&1 &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true; wait "$MONITOR_PID" 2>/dev/null || true' EXIT

printf 'BW_IMPLEMENTATION=%q BALANCE_THRESHOLD=%q python train.py -s %q -m %q --iterations %q --test_iterations %q --save_iterations %q --eval --data_device cpu --ssim_backend %q --quiet\n' \
  "$ARC_MODE" "$THRESHOLD" "$SCENE" "$MODEL" "$ITERATIONS" "$ITERATIONS" "$ITERATIONS" "$SSIM_BACKEND" > "$LOG"
START_NS="$(date +%s%N)"
set +e
python "$ROOT/train.py" -s "$SCENE" -m "$MODEL" --iterations "$ITERATIONS" \
  --test_iterations "$ITERATIONS" --save_iterations "$ITERATIONS" --eval --data_device cpu \
  --ssim_backend "$SSIM_BACKEND" --quiet >> "$LOG" 2>&1
STATUS=$?
# Keep diagnostics best-effort if training failed, so they cannot mask its status.
if (( STATUS == 0 )); then set -e; fi
END_NS="$(date +%s%N)"
python - "$START_NS" "$END_NS" "$STATUS" > "$TIMING" <<'PY'
import sys
start, end, status = map(int, sys.argv[1:])
print(f'e2e_training_wall_s={(end-start)/1e9:.9f}')
print(f'train_exit_code={status}')
PY
kill "$MONITOR_PID" 2>/dev/null || true
wait "$MONITOR_PID" 2>/dev/null || true
trap - EXIT
{
  date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
  nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,memory.used,memory.total,utilization.gpu --format=csv
  echo '--- compute processes ---'
  nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
} > "$AFTER" 2>&1

grep -E 'ARC mode=|Training loop wall time|Training complete\.' "$LOG" || true
[[ "$STATUS" -eq 0 ]] || exit "$STATUS"
