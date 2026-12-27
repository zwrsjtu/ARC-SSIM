#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ITERATIONS="${ITERATIONS:-7000}"
LOG_ROOT="$ROOT/reproduction/logs"
export TORCH_HOME="${TORCH_HOME:-/root/autodl-tmp/torch_cache}"
mkdir -p "$LOG_ROOT"
mkdir -p "$TORCH_HOME"
for method in baseline sw_b sw_s; do
  model="$ROOT/output/playroom/$method"
  render_dir="$model/test/ours_${ITERATIONS}/renders"
  gt_dir="$model/test/ours_${ITERATIONS}/gt"
  [[ -f "$model/point_cloud/iteration_${ITERATIONS}/point_cloud.ply" ]] || { echo "Missing final model: $model" >&2; exit 2; }
  if [[ -d "$render_dir" && -d "$gt_dir" ]] && find "$render_dir" -type f -name '*.png' -print -quit | grep -q .; then
    echo "Test render already present: $method"
  else
    if [[ -e "$model/test/ours_${ITERATIONS}" ]]; then echo "Refusing to overwrite partial render directory: $model/test/ours_${ITERATIONS}" >&2; exit 3; fi
    python "$ROOT/render.py" -m "$model" --skip_train 2>&1 | tee "$LOG_ROOT/render_${method}.log"
  fi
  python "$ROOT/metrics.py" -m "$model" 2>&1 | tee "$LOG_ROOT/metrics_${method}.log"
  [[ -s "$model/results.json" ]] || { echo "Official metrics did not produce results.json for $method" >&2; exit 4; }
done
python "$ROOT/reproduction/stage1/scripts/collect_results.py" --root "$ROOT" --iterations "$ITERATIONS" --threshold "${BALANCE_THRESHOLD:-8}"
python "$ROOT/reproduction/stage1/scripts/plot_results.py" --root "$ROOT"
