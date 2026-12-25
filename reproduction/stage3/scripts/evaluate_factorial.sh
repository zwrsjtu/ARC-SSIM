#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENV_PREFIX="/root/autodl-tmp/arc_repro"
export PATH="$ENV_PREFIX/bin:$PATH"
export CUDA_HOME="$ENV_PREFIX"
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$ENV_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=8.6
export CUDA_VISIBLE_DEVICES=0
MODELS=(A_run1 B_run1 C_run1 D_run1)
for name in "${MODELS[@]}"; do
  model="$ROOT/output/stage3/factorial/$name"
  renders="$model/test/ours_7000"
  log="$ROOT/reproduction/stage3/logs/render_${name}.log"
  [[ -f "$model/point_cloud/iteration_7000/point_cloud.ply" ]] || { echo "Missing model for $name" >&2; exit 2; }
  [[ ! -e "$renders" && ! -e "$log" ]] || { echo "Refusing to overwrite render output/log for $name" >&2; exit 3; }
  {
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
  } > "$ROOT/reproduction/stage3/logs/render_${name}_gpu_before.txt" 2>&1
  python "$ROOT/render.py" -m "$model" --iteration 7000 --skip_train --quiet > "$log" 2>&1
  {
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
  } > "$ROOT/reproduction/stage3/logs/render_${name}_gpu_after.txt" 2>&1
  echo "Rendered $name"
done
METRIC_LOG="$ROOT/reproduction/stage3/logs/factorial_quality_metrics.log"
[[ ! -e "$METRIC_LOG" ]] || { echo "Refusing to overwrite $METRIC_LOG" >&2; exit 3; }
python "$ROOT/metrics.py" -m \
  "$ROOT/output/stage3/factorial/A_run1" \
  "$ROOT/output/stage3/factorial/B_run1" \
  "$ROOT/output/stage3/factorial/C_run1" \
  "$ROOT/output/stage3/factorial/D_run1" > "$METRIC_LOG" 2>&1
cat "$METRIC_LOG"
