#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENV_PREFIX="/root/autodl-tmp/arc_repro"
MODEL="$ROOT/output/stage3/drjohnson/arc"
SCENE="${DRJOHNSON_PATH:-/root/autodl-tmp/datasets/tandt_db/db/drjohnson}"
export PATH="$ENV_PREFIX/bin:$PATH" CUDA_HOME="$ENV_PREFIX"
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$ENV_PREFIX/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=8.6 CUDA_VISIBLE_DEVICES=0 BALANCE_THRESHOLD=8
[[ -f "$MODEL/point_cloud/iteration_7000/point_cloud.ply" ]] || { echo "Missing fixed model: $MODEL" >&2; exit 2; }

for mode in 0 1; do
  if [[ "$mode" == 0 ]]; then label=baseline; else label=sw_b; fi
  output="$ROOT/reproduction/stage3/results/drjohnson_kernel_${label}_eval_retry.csv"
  log="$ROOT/reproduction/stage3/logs/drjohnson_kernel_${label}_eval_retry.log"
  [[ ! -e "$output" && ! -e "${output%.csv}_raw.csv" && ! -e "${output%.csv}_profiler.csv" && ! -e "$log" ]] || {
    echo "Refusing to overwrite kernel profile artifacts for $label" >&2; exit 3;
  }
  export BW_IMPLEMENTATION="$mode"
  printf 'BW_IMPLEMENTATION=%s BALANCE_THRESHOLD=8 CUDA_VISIBLE_DEVICES=0 python reproduction/stage3/scripts/ssim_bottleneck.py -s %q -m %q --eval --scene-name drjohnson --iteration 7000 --view-count 5 --warmup 20 --measure 50 --output %q\n' \
    "$mode" "$SCENE" "$MODEL" "$output" > "$log"
  {
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
  } >> "$log" 2>&1
  python "$ROOT/reproduction/stage3/scripts/ssim_bottleneck.py" -s "$SCENE" -m "$MODEL" \
    --eval --scene-name drjohnson --iteration 7000 --view-count 5 --warmup 20 --measure 50 \
    --output "$output" >> "$log" 2>&1
  {
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
  } >> "$log" 2>&1
done
