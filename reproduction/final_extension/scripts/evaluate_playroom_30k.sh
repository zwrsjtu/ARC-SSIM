#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_ROOT="${LONG_OUTPUT_ROOT:-$ROOT/output/final_extension/playroom_30k}"
LOG_ROOT="${LONG_LOG_ROOT:-$ROOT/output/final_extension/logs}"
METHODS=(baseline arc combined)
ITERATIONS=(7000 15000 30000)

require_new() {
  if [[ -e "$1" || -L "$1" ]]; then
    echo "Refusing to overwrite: $1" >&2
    exit "$2"
  fi
}

# Check the entire batch before starting the monitor or rendering the first view.
for log in "$LOG_ROOT"/playroom_30k_evaluation_{wall.txt,gpu.csv,gpu_before.txt,gpu_after.txt}; do
  require_new "$log" 4
done
for method in "${METHODS[@]}"; do
  model="$OUT_ROOT/$method"
  require_new "$model/results.json" 6
  require_new "$model/per_view.json" 6
  require_new "$LOG_ROOT/metrics_playroom_30k_${method}.log" 4
  for iteration in "${ITERATIONS[@]}"; do
    require_new "$model/test/ours_${iteration}" 3
    require_new "$LOG_ROOT/render_playroom_30k_${method}_${iteration}.log" 4
    ply="$model/point_cloud/iteration_${iteration}/point_cloud.ply"
    [[ -f "$ply" && -s "$ply" ]] || { echo "Missing or empty checkpoint: $ply" >&2; exit 2; }
  done
done
for method in "${METHODS[@]}"; do
  config="$OUT_ROOT/$method/cfg_args"
  [[ -f "$config" && -s "$config" ]] || { echo "Missing or empty config: $config" >&2; exit 2; }
done
mkdir -p "$LOG_ROOT"
{
  date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
  nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,memory.used,memory.total,utilization.gpu --format=csv
  echo '--- compute processes ---'
  nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
} > "$LOG_ROOT/playroom_30k_evaluation_gpu_before.txt" 2>&1
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 1 > "$LOG_ROOT/playroom_30k_evaluation_gpu.csv" 2>&1 &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true; wait "$MONITOR_PID" 2>/dev/null || true' EXIT
START_NS="$(date +%s%N)"
for method in "${METHODS[@]}"; do
  model="$OUT_ROOT/$method"
  for iteration in "${ITERATIONS[@]}"; do
    target="$model/test/ours_${iteration}"
    python "$ROOT/render.py" -m "$model" --iteration "$iteration" --skip_train --quiet \
      > "$LOG_ROOT/render_playroom_30k_${method}_${iteration}.log" 2>&1
    [[ -d "$target/renders" && -d "$target/gt" ]] || { echo "Incomplete render output: $target" >&2; exit 5; }
  done
  python "$ROOT/metrics.py" -m "$model" > "$LOG_ROOT/metrics_playroom_30k_${method}.log" 2>&1
  [[ -s "$model/results.json" && -s "$model/per_view.json" ]] || { echo "Metrics missing: $model" >&2; exit 7; }
done
END_NS="$(date +%s%N)"
python - "$START_NS" "$END_NS" > "$LOG_ROOT/playroom_30k_evaluation_wall.txt" <<'PY'
import sys
a,b=map(int,sys.argv[1:])
print(f'render_and_metrics_wall_s={(b-a)/1e9:.9f}')
PY
kill "$MONITOR_PID" 2>/dev/null || true
wait "$MONITOR_PID" 2>/dev/null || true
trap - EXIT
{
  date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
  nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,clocks.gr,memory.used,memory.total,utilization.gpu --format=csv
} > "$LOG_ROOT/playroom_30k_evaluation_gpu_after.txt" 2>&1
