#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 ]]; then echo "usage: $0 baseline|arc|combined" >&2; exit 2; fi
METHOD="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCENE="${PLAYROOM_PATH:?Set PLAYROOM_PATH to the Playroom COLMAP scene}"
OUT_ROOT="${LONG_OUTPUT_ROOT:-$ROOT/output/final_extension/playroom_30k}"
LOG_ROOT="${LONG_LOG_ROOT:-$ROOT/output/final_extension/logs}"
THRESHOLD="${BALANCE_THRESHOLD:-8}"
case "$METHOD" in
  baseline) ARC_MODE=0; SSIM_BACKEND=torch ;;
  arc) ARC_MODE=1; SSIM_BACKEND=torch ;;
  combined) ARC_MODE=1; SSIM_BACKEND=fused ;;
  *) echo "unknown method: $METHOD" >&2; exit 2 ;;
esac
[[ -f "$SCENE/sparse/0/cameras.bin" ]] || { echo "Missing COLMAP scene: $SCENE" >&2; exit 2; }
MODEL="$OUT_ROOT/$METHOD"
LOG="$LOG_ROOT/playroom_30k_${METHOD}.log"
SAMPLES="$LOG_ROOT/playroom_30k_${METHOD}_gpu.csv"
WALL="$LOG_ROOT/playroom_30k_${METHOD}_wall.txt"
BEFORE="$LOG_ROOT/playroom_30k_${METHOD}_gpu_before.txt"
AFTER="$LOG_ROOT/playroom_30k_${METHOD}_gpu_after.txt"
for path in "$MODEL" "$LOG" "$SAMPLES" "$WALL" "$BEFORE" "$AFTER"; do
  if [[ -e "$path" || -L "$path" ]]; then
    echo "Refusing to overwrite existing run artifact: $path" >&2
    exit 3
  fi
done
mkdir -p "$OUT_ROOT" "$LOG_ROOT"
export BW_IMPLEMENTATION="$ARC_MODE" BALANCE_THRESHOLD="$THRESHOLD" PYTHONUNBUFFERED=1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
{
  date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
  nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
  echo '--- compute processes ---'
  nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
} > "$BEFORE" 2>&1
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 1 > "$SAMPLES" 2>&1 &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true; wait "$MONITOR_PID" 2>/dev/null || true' EXIT
printf 'BW_IMPLEMENTATION=%s BALANCE_THRESHOLD=%s python train.py -s %q -m %q --iterations 30000 --test_iterations 7000 15000 30000 --save_iterations 7000 15000 --stage_timing_interval 5000 --eval --data_device cpu --ssim_backend %s --quiet\n' \
  "$ARC_MODE" "$THRESHOLD" "$SCENE" "$MODEL" "$SSIM_BACKEND" > "$LOG"
START_NS="$(date +%s%N)"
set +e
python "$ROOT/train.py" -s "$SCENE" -m "$MODEL" --iterations 30000 \
  --test_iterations 7000 15000 30000 --save_iterations 7000 15000 \
  --stage_timing_interval 5000 --eval --data_device cpu --ssim_backend "$SSIM_BACKEND" --quiet >> "$LOG" 2>&1
STATUS=$?
# Keep diagnostics best-effort if training failed, so they cannot mask its status.
if (( STATUS == 0 )); then set -e; fi
END_NS="$(date +%s%N)"
python - "$START_NS" "$END_NS" "$STATUS" > "$WALL" <<'PY'
import sys
a,b,rc=map(int,sys.argv[1:])
print(f'e2e_training_wall_s={(b-a)/1e9:.9f}')
print(f'train_exit_code={rc}')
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
[[ -s "$MODEL/training_timing.csv" && -s "$MODEL/training_stage_timing.csv" ]] || {
  echo "Training timing outputs missing: $MODEL" >&2; exit 5;
}
