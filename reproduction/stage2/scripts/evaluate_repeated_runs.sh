#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ITERATIONS=7000
TORCH_HOME="${TORCH_HOME:-/root/autodl-tmp/torch_cache}"
export TORCH_HOME
LOG_BASE="$ROOT/reproduction/stage2/logs/repeats"
MODEL_BASE="$ROOT/output/playroom/stage2/repeats"
mkdir -p "$LOG_BASE"
for run_id in r2 r3; do
  for method in baseline sw_b sw_s; do
    model="$MODEL_BASE/$run_id/$method"
    final="$model/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"
    test_dir="$model/test/ours_${ITERATIONS}"
    [[ -f "$final" ]] || { echo "Missing final model: $model" >&2; exit 2; }
    if [[ -d "$test_dir/renders" && -d "$test_dir/gt" ]]; then
      count=$(find "$test_dir/renders" -type f -name '*.png' | wc -l)
      if [[ "$count" -ne 29 ]]; then echo "Unexpected/partial test render set: $model ($count images)" >&2; exit 3; fi
      echo "Test renders already present: $run_id/$method"
    else
      if [[ -e "$test_dir" ]]; then echo "Refusing to overwrite partial render directory: $test_dir" >&2; exit 4; fi
      python "$ROOT/render.py" -m "$model" --skip_train > "$LOG_BASE/render_${run_id}_${method}.log" 2>&1
    fi
    python "$ROOT/metrics.py" -m "$model" > "$LOG_BASE/metrics_${run_id}_${method}.log" 2>&1
    [[ -s "$model/results.json" && -s "$model/per_view.json" ]] || { echo "Official metric outputs missing for $model" >&2; exit 5; }
  done
done
