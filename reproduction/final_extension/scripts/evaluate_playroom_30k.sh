#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_ROOT="${LONG_OUTPUT_ROOT:-$ROOT/output/final_extension/playroom_30k}"
LOG_ROOT="${LONG_LOG_ROOT:-$ROOT/output/final_extension/logs}"
mkdir -p "$LOG_ROOT"
for method in baseline arc combined; do
  model="$OUT_ROOT/$method"
  [[ -f "$model/point_cloud/iteration_30000/point_cloud.ply" ]] || { echo "Missing final model: $model" >&2; exit 2; }
  for iteration in 7000 15000 30000; do
    target="$model/test/ours_${iteration}"
    [[ ! -e "$target" ]] || { echo "Refusing to overwrite render directory: $target" >&2; exit 3; }
  done
done
[[ ! -e "$LOG_ROOT/playroom_30k_evaluation_wall.txt" ]] || { echo "Refusing to overwrite evaluation timing" >&2; exit 4; }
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
for method in baseline arc combined; do
  model="$OUT_ROOT/$method"
  for iteration in 7000 15000 30000; do
    target="$model/test/ours_${iteration}"
    python "$ROOT/render.py" -m "$model" --iteration "$iteration" --skip_train --quiet \
      > "$LOG_ROOT/render_playroom_30k_${method}_${iteration}.log" 2>&1
    [[ -d "$target/renders" && -d "$target/gt" ]] || { echo "Incomplete render output: $target" >&2; exit 5; }
  done
  [[ ! -e "$model/results.json" && ! -e "$model/per_view.json" ]] || { echo "Refusing to overwrite metrics: $model" >&2; exit 6; }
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
