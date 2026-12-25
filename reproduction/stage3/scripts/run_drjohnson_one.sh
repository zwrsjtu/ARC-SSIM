#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then echo "usage: $0 GROUP ARC_MODE SSIM_BACKEND" >&2; exit 2; fi
GROUP="$1"; ARC_MODE="$2"; SSIM_BACKEND="$3"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENV_PREFIX="/root/autodl-tmp/arc_repro"
SCENE="${DRJOHNSON_PATH:-/root/autodl-tmp/datasets/tandt_db/db/drjohnson}"
[[ -f "$SCENE/sparse/0/cameras.bin" ]] || { echo "Missing scene: $SCENE" >&2; exit 2; }
MODEL="$ROOT/output/stage3/drjohnson/$GROUP"
LOG="$ROOT/reproduction/stage3/logs/drjohnson_${GROUP}.log"
TIMING="$ROOT/reproduction/stage3/logs/drjohnson_${GROUP}_wall_time.txt"
GPU_SAMPLES="$ROOT/reproduction/stage3/logs/drjohnson_${GROUP}_nvidia_smi.csv"
[[ ! -e "$MODEL" && ! -e "$LOG" && ! -e "$TIMING" && ! -e "$GPU_SAMPLES" ]] || { echo "Refusing to overwrite existing run artifacts for $GROUP" >&2; exit 3; }
export PATH="$ENV_PREFIX/bin:$PATH" CUDA_HOME="$ENV_PREFIX" TORCH_CUDA_ARCH_LIST=8.6
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$ENV_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export BW_IMPLEMENTATION="$ARC_MODE" BALANCE_THRESHOLD=8 CUDA_VISIBLE_DEVICES=0
{
  date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
  nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
  nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
} > "$ROOT/reproduction/stage3/logs/drjohnson_${GROUP}_gpu_before.txt" 2>&1
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 1 > "$GPU_SAMPLES" 2>&1 &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true; wait "$MONITOR_PID" 2>/dev/null || true' EXIT
printf 'BW_IMPLEMENTATION=%s BALANCE_THRESHOLD=8 python train.py -s %q -m %q --iterations 7000 --test_iterations 7000 --save_iterations 7000 --eval --data_device cpu --ssim_backend %s --quiet\n' "$ARC_MODE" "$SCENE" "$MODEL" "$SSIM_BACKEND" > "$LOG"
E2E_START_NS="$(date +%s%N)"
set +e
python "$ROOT/train.py" -s "$SCENE" -m "$MODEL" --iterations 7000 \
  --test_iterations 7000 --save_iterations 7000 --eval --data_device cpu \
  --ssim_backend "$SSIM_BACKEND" --quiet >> "$LOG" 2>&1
TRAIN_RC=$?
set -e
E2E_END_NS="$(date +%s%N)"
python - "$E2E_START_NS" "$E2E_END_NS" "$TRAIN_RC" > "$TIMING" <<'PY'
import sys
start,end,rc=map(int,sys.argv[1:])
print(f'e2e_training_wall_s={(end-start)/1e9:.9f}')
print(f'train_exit_code={rc}')
PY
kill "$MONITOR_PID" 2>/dev/null || true
wait "$MONITOR_PID" 2>/dev/null || true
trap - EXIT
{
  date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
  nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
  nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
} > "$ROOT/reproduction/stage3/logs/drjohnson_${GROUP}_gpu_after.txt" 2>&1
cat "$TIMING"
grep -E 'ARC mode=|Training loop wall time|Training complete\.' "$LOG" || true
[[ $TRAIN_RC -eq 0 ]]
