#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PLAYROOM_PATH="${PLAYROOM_PATH:-/root/autodl-tmp/datasets/tandt_db/db/playroom}"
OUT_ROOT="$ROOT/reproduction/results/smoke/playroom"
mkdir -p "$OUT_ROOT" "$ROOT/reproduction/logs"
[[ -d "$PLAYROOM_PATH/images" && -f "$PLAYROOM_PATH/sparse/0/cameras.bin" ]] || { echo "Invalid Playroom dataset path: $PLAYROOM_PATH" >&2; exit 2; }
for spec in '0 baseline' '1 sw_b' '2 sw_s'; do
  read -r mode method <<< "$spec"
  model="$OUT_ROOT/$method"
  log="$ROOT/reproduction/logs/smoke_${method}.log"
  if [[ -f "$model/point_cloud/iteration_100/point_cloud.ply" ]]; then
    echo "Smoke test already complete: $method"
    continue
  fi
  if [[ -e "$model" ]]; then echo "Refusing to overwrite incomplete smoke output: $model" >&2; exit 3; fi
  mkdir -p "$model"
  echo "Smoke test method=$method mode=$mode threshold=8; output=$model"
  set +e
  BW_IMPLEMENTATION="$mode" BALANCE_THRESHOLD=8 PYTHONUNBUFFERED=1 \
    python "$ROOT/train.py" -s "$PLAYROOM_PATH" -m "$model" --iterations 100 \
      --test_iterations 100 --save_iterations 100 --eval --data_device cpu \
      > "$log" 2>&1
  status=$?
  set -e
  if [[ "$status" -ne 0 ]]; then tail -60 "$log"; exit "$status"; fi
  MODE="$mode" LOG="$log" MODEL="$model" python - <<'PY'
import math, os, re, sys
mode = int(os.environ['MODE'])
log = open(os.environ['LOG'], errors='replace').read()
if re.search(r'illegal memory access|out of memory|CUDA error|device-side assert', log, re.I):
    raise SystemExit('CUDA failure marker found in smoke log')
expected = {0: 'BW IMPLEMENTATION: ORIGINAL', 1: 'BW IMPLEMENTATION: BUTTERFLY', 2: 'BW IMPLEMENTATION: SERIALIZED'}[mode]
if expected not in log or 'BALANCE_THRESHOLD: 8' not in log:
    raise SystemExit(f'mode/threshold marker not found: expected {expected!r} and threshold 8')
if 'Training complete.' not in log:
    raise SystemExit('training completion marker missing')
losses = re.findall(r'Loss[=:]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)', log)
if not losses:
    raise SystemExit('no progress loss values found')
values = [float(x) for x in losses]
if not all(math.isfinite(x) for x in values):
    raise SystemExit('NaN or Inf detected in progress losses')
if values[-1] < 0 or values[-1] > 10:
    raise SystemExit(f'final displayed loss outside expected range: {values[-1]}')
ply = os.path.join(os.environ['MODEL'], 'point_cloud/iteration_100/point_cloud.ply')
if not os.path.isfile(ply):
    raise SystemExit('final smoke PLY missing')
print(f'Smoke OK: mode={mode}, threshold=8, displayed_loss={values[-1]:.8g}, PLY={ply}')
PY
done
