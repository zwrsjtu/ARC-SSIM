#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STAGE="$ROOT/reproduction/stage2"
SCENE="${PLAYROOM_PATH:-/root/autodl-tmp/datasets/tandt_db/db/playroom}"
RAW="$STAGE/results/repeated_kernel_raw"
REF="$STAGE/results/repeated_kernel_unused_refs"
LOG="$STAGE/logs/repeated_kernel"
mkdir -p "$RAW" "$REF" "$LOG"
[[ -d "$SCENE/images" && -f "$SCENE/sparse/0/cameras.bin" ]] || { echo "Invalid Playroom path: $SCENE" >&2; exit 2; }
snapshot() {
  local tag="$1"
  {
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,power.limit,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv
    echo '--- compute processes ---'
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
  } > "$LOG/${tag}.txt" 2>&1
}
run_one() {
  local run_id="$1" method="$2" mode="$3" rep="$4"
  local model
  if [[ "$run_id" == r1 ]]; then model="$ROOT/output/playroom/$method"; else model="$ROOT/output/playroom/stage2/repeats/$run_id/$method"; fi
  [[ -f "$model/point_cloud/iteration_7000/point_cloud.ply" ]] || { echo "Missing trained PLY: $model" >&2; exit 3; }
  local config="$RAW/$run_id/$method/threshold_8/rep_$rep"
  if [[ -d "$config" ]]; then
    for done_file in "$config"/attempt_*/complete.txt; do
      if [[ -s "$done_file" ]]; then echo "Already profiled: $run_id/$method"; return; fi
    done
  else mkdir -p "$config"; fi
  local n=1 dir stem latency kernel gradient
  while :; do dir=$(printf '%s/attempt_%02d' "$config" "$n"); [[ -e "$dir" ]] || break; n=$((n+1)); done
  mkdir -p "$dir"
  stem="${run_id}_${method}_r${rep}_a${n}"
  latency="$dir/latency.csv";kernel="$dir/kernel.csv";gradient="$dir/gradient.csv"
  printf 'cd %q\nBW_IMPLEMENTATION=%q BALANCE_THRESHOLD=8 PYTHONUNBUFFERED=1 python reproduction/stage2/scripts/fixed_backward_benchmark.py --scene-name playroom --iteration 7000 --rep %q --view-count 5 --warmup 20 --measure 50 -s %q -m %q --eval --data_device cpu --reference-dir %q --latency-csv %q --kernel-csv %q --gradient-csv %q --skip-gradient-validation\n' \
    "$ROOT" "$mode" "$rep" "$SCENE" "$model" "$REF" "$latency" "$kernel" "$gradient" > "$dir/command.txt"
  snapshot "before_${stem}"
  nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits -l 1 \
    > "$dir/gpu_samples.csv" 2> "$dir/nvidia_smi.err" &
  local monitor=$! start_ns end_ns status
  start_ns=$(date +%s%N)
  set +e
  (cd "$ROOT" && env BW_IMPLEMENTATION="$mode" BALANCE_THRESHOLD=8 PYTHONUNBUFFERED=1 \
    python reproduction/stage2/scripts/fixed_backward_benchmark.py --scene-name playroom --iteration 7000 --rep "$rep" \
      --view-count 5 --warmup 20 --measure 50 -s "$SCENE" -m "$model" --eval --data_device cpu \
      --reference-dir "$REF" --latency-csv "$latency" --kernel-csv "$kernel" --gradient-csv "$gradient" \
      --skip-gradient-validation) > "$dir/run.log" 2>&1
  status=$?
  set -e
  end_ns=$(date +%s%N)
  awk -v s="$start_ns" -v e="$end_ns" 'BEGIN { printf "%.6f\n", (e-s)/1000000000 }' > "$dir/wall_time_s.txt"
  kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true
  snapshot "after_${stem}"
  printf 'exit_status=%s\nrun_id=%s\nmethod=%s\nmode=%s\nthreshold=8\n' "$status" "$run_id" "$method" "$mode" > "$dir/status.txt"
  [[ "$status" -eq 0 && -s "$latency" && -s "$kernel" && -s "$gradient" ]] || { tail -80 "$dir/run.log"; exit "${status:-4}"; }
  case "$method" in
    baseline) marker='BW IMPLEMENTATION: ORIGINAL (no optimization)' ;;
    sw_b) marker='BW IMPLEMENTATION: BUTTERFLY (SW-B)' ;;
    sw_s) marker='BW IMPLEMENTATION: SERIALIZED (SW-S)' ;;
  esac
  grep -Fq "$marker" "$dir/run.log" && grep -Fq 'BALANCE_THRESHOLD: 8' "$dir/run.log" || { echo "Mode/threshold verification failed: $dir" >&2; exit 5; }
  touch "$dir/complete.txt"
  echo "Completed checkpoint profiling: $run_id/$method"
}
# Rotate method order between training replicates to reduce thermal/order effects.
for spec in 'r1 baseline 0 1' 'r1 sw_b 1 1' 'r1 sw_s 2 1' \
            'r2 sw_s 2 2' 'r2 baseline 0 2' 'r2 sw_b 1 2' \
            'r3 sw_b 1 3' 'r3 sw_s 2 3' 'r3 baseline 0 3'; do
  read -r run_id method mode rep <<< "$spec"
  run_one "$run_id" "$method" "$mode" "$rep"
done
python "$STAGE/scripts/collect_repeated_kernel_profiles.py" --stage-root "$STAGE"
