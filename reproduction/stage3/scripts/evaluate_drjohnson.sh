#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENV_PREFIX="/root/autodl-tmp/arc_repro"
export PATH="$ENV_PREFIX/bin:$PATH"
export CUDA_HOME="$ENV_PREFIX"
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$ENV_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=8.6 CUDA_VISIBLE_DEVICES=0

for name in baseline arc arc_fused; do
  model="$ROOT/output/stage3/drjohnson/$name"
  renders="$model/test/ours_7000"
  log="$ROOT/reproduction/stage3/logs/drjohnson_render_${name}.log"
  [[ -f "$model/point_cloud/iteration_7000/point_cloud.ply" ]] || { echo "Missing model: $model" >&2; exit 2; }
  [[ ! -e "$renders" && ! -e "$log" ]] || { echo "Refusing to overwrite: $renders or $log" >&2; exit 3; }
  {
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
  } > "$ROOT/reproduction/stage3/logs/drjohnson_render_${name}_gpu_before.txt" 2>&1
  python "$ROOT/render.py" -m "$model" --iteration 7000 --skip_train --quiet > "$log" 2>&1
  {
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
  } > "$ROOT/reproduction/stage3/logs/drjohnson_render_${name}_gpu_after.txt" 2>&1
  echo "Rendered DrJohnson $name"
done

metric_log="$ROOT/reproduction/stage3/logs/drjohnson_quality_metrics.log"
[[ ! -e "$metric_log" ]] || { echo "Refusing to overwrite: $metric_log" >&2; exit 3; }
python "$ROOT/metrics.py" -m \
  "$ROOT/output/stage3/drjohnson/baseline" \
  "$ROOT/output/stage3/drjohnson/arc" \
  "$ROOT/output/stage3/drjohnson/arc_fused" > "$metric_log" 2>&1
cat "$metric_log"
