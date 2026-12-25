#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENV_PREFIX="/root/autodl-tmp/arc_repro"
SCENE="${PLAYROOM_PATH:-/root/autodl-tmp/datasets/tandt_db/db/playroom}"
MODEL="$ROOT/output/playroom/sw_b"
OUT="$ROOT/reproduction/stage3/results/ssim_bottleneck_audited.csv"
LOG="$ROOT/reproduction/stage3/logs/ssim_bottleneck_audited.log"
[[ -f "$SCENE/sparse/0/cameras.bin" && -f "$MODEL/point_cloud/iteration_7000/point_cloud.ply" ]] || { echo 'Missing existing Playroom data or SW-B checkpoint' >&2; exit 2; }
[[ ! -e "$OUT" && ! -e "$LOG" ]] || { echo "Refusing to overwrite $OUT or $LOG" >&2; exit 3; }
export PATH="$ENV_PREFIX/bin:$PATH"
export CUDA_HOME="$ENV_PREFIX"
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$ENV_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=8.6
export BW_IMPLEMENTATION=1
export BALANCE_THRESHOLD=8
mkdir -p "$(dirname "$OUT")"
{
  date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
  nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
  nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
} > "$ROOT/reproduction/stage3/logs/gpu_before_bottleneck_audited.txt" 2>&1
python "$ROOT/reproduction/stage3/scripts/ssim_bottleneck.py" \
  --scene-name playroom --iteration 7000 --view-count 5 --warmup 20 --measure 50 \
  -s "$SCENE" -m "$MODEL" --eval --data_device cpu --output "$OUT" \
  > "$LOG" 2>&1
{
  date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
  nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
  nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
} > "$ROOT/reproduction/stage3/logs/gpu_after_bottleneck_audited.txt" 2>&1
touch "$ROOT/reproduction/stage3/logs/ssim_bottleneck_audited.complete"
