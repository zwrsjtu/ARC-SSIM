# ARC-SW reproduction — stage 2

This directory contains additional independent runs, a fixed-state threshold sweep, and the DrJohnson cross-scene experiment. The original first-stage files under `reproduction/` and `output/playroom/{baseline,sw_b,sw_s}` are retained unchanged.

## Environment and safety

The existing Conda environment is `/root/autodl-tmp/arc_repro`. Activate it before invoking scripts:

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/arc_repro
```

The wrappers refuse to overwrite existing model outputs. Completed benchmark attempts are skipped; failed attempts and logs remain under `logs/` and `results/*_raw/`. Training and fixed-workload runs are serialized on GPU 0.

## Run additional Playroom replicates

```bash
bash reproduction/stage2/scripts/run_repeated_training.sh
bash reproduction/stage2/scripts/evaluate_repeated_runs.sh
python reproduction/stage2/scripts/collect_repeated_runs.py --root .
bash reproduction/stage2/scripts/run_repeated_kernel_profiles.sh
python reproduction/stage2/scripts/plot_repeated_results.py --stage-root reproduction/stage2
```

The three-run analysis includes the original phase-one run only after checking its command, stdout mode marker, threshold, iteration count, and evaluation configuration. Between-run sample SD is reported separately from within-run iteration SD and test-view SD. The checkpoint profiler separately measures the backward kernel and full backward CUDA Event interval on five fixed views for each run's own final model; this profiling is outside the formal training wall time.

## Fixed-state threshold and gradient experiment

```bash
bash reproduction/stage2/scripts/run_threshold_sweep.sh
```

Each threshold/mode is a fresh process because the rasterizer caches environment variables on first backward. This uses the same Playroom 7000-step baseline PLY, five fixed official test cameras, the original training loss, 20 warm-up backward passes, and 50 CUDA Event backward samples per view. It performs no optimizer updates or densification. A separate one-pass PyTorch Profiler capture measures the rasterizer backward kernel. Gradient tensors are checked against per-view Baseline gradients.

## DrJohnson cross-scene experiment

```bash
bash reproduction/stage2/scripts/run_drjohnson.sh
bash reproduction/stage2/scripts/evaluate_drjohnson.sh
bash reproduction/stage2/scripts/run_cross_scene_fixed_benchmark.sh
```

The fixed-state benchmark loads the common DrJohnson Baseline checkpoint and uses the same five camera indices and measurement settings for all modes. It is separate from each method's trained model and is used for controlled kernel comparisons.

## Full-training Amdahl measurements

```bash
bash reproduction/stage2/scripts/run_amdahl_profiles.sh
python reproduction/stage2/scripts/analyze_amdahl.py --repo-root .
python reproduction/stage2/scripts/plot_stage2_final.py --stage-root reproduction/stage2
```

The Amdahl wrapper temporarily applies `patches/train_backward_event_instrumentation.patch` to capture backward CUDA Event intervals in a separate three-mode 7000-step run, then restores `train.py` if the script applied the patch. The normal repeated-run and DrJohnson training measurements do not use this instrumentation.

## Results

- Raw per-run training measurements: `results/repeated_runs.csv`
- Mean and between-run sample SD: `results/repeated_runs_summary.csv`
- Threshold timings and speedups: `results/threshold_ablation.csv`
- Per-view threshold data: `results/threshold_latency_by_view.csv`
- Gradient checks: `results/gradient_validation.csv` and `gradient_validation_summary.csv`
- DrJohnson metrics/timings: `results/cross_scene_benchmark.csv` and `cross_scene_quality.csv`
- Derived Amdahl analysis: `results/amdahl_analysis.csv`
- Scripts and exact command/log/telemetry records: `scripts/` and `logs/`
- Figures use English labels and are saved as ≥300-DPI PNG and vector PDF in `figures/`.

An `NA` denotes an unavailable measurement. No Nsight hardware-counter values are inferred where access is denied.

## Completed measurements

- Playroom formal training: 3 independent runs per method after including the verified phase-one run. E2E mean ± SD: Baseline 280.674 ± 1.082 s, SW-B 197.973 ± 1.046 s, SW-S 249.636 ± 2.961 s.
- Fixed-state Playroom threshold scan: all 9 requested thresholds for SW-B and SW-S, 3 processes, 5 fixed views, 20 warm-up and 50 timed backward passes per view. SW-B kernel/full-backward minima are threshold 16/12; SW-S minima are 28/32.
- DrJohnson: one 7000-step training per mode; 33 test views; fixed Baseline checkpoint benchmark uses three processes per mode.
- Amdahl: 7000 backward Event samples per mode. The temporary measurement hook was removed after the run; `git diff -- train.py` is empty.
- Run logs, pre/post GPU snapshots, utilization samples, failed attempts and worker time accounting are retained under `logs/` and `results/*_raw/`. See [`../stage2_report.md`](../stage2_report.md), [`../../reproduction_report_v2.md`](../../reproduction_report_v2.md), and [`../../presentation_results.md`](../../presentation_results.md).
