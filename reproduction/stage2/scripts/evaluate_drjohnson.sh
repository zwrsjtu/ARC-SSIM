#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOG_ROOT="$ROOT/reproduction/stage2/logs/cross_scene"
export TORCH_HOME="${TORCH_HOME:-/root/autodl-tmp/torch_cache}"
for method in baseline sw_b sw_s; do
  model="$ROOT/output/drjohnson/stage2/$method"
  final="$model/point_cloud/iteration_7000/point_cloud.ply"
  test_dir="$model/test/ours_7000"
  [[ -f "$final" ]] || { echo "Missing final DrJohnson model: $model" >&2; exit 2; }
  if [[ -d "$test_dir/renders" && -d "$test_dir/gt" ]]; then
    count=$(find "$test_dir/renders" -type f -name '*.png' | wc -l)
    [[ "$count" -gt 0 ]] || { echo "Empty render set: $test_dir" >&2; exit 3; }
    echo "Test render already present: $method ($count views)"
  else
    [[ ! -e "$test_dir" ]] || { echo "Refusing partial render overwrite: $test_dir" >&2; exit 4; }
    python "$ROOT/render.py" -m "$model" --skip_train > "$LOG_ROOT/render_${method}.log" 2>&1
  fi
  if [[ -s "$model/results.json" && -s "$model/per_view.json" ]]; then
    echo "Metrics already complete: $method"
  elif [[ -e "$model/results.json" || -e "$model/per_view.json" ]]; then
    echo "Refusing to overwrite partial metric outputs: $model" >&2
    exit 5
  else
    python "$ROOT/metrics.py" -m "$model" > "$LOG_ROOT/metrics_${method}.log" 2>&1
    [[ -s "$model/results.json" && -s "$model/per_view.json" ]] || { echo "Metric outputs missing: $model" >&2; exit 5; }
  fi
done
