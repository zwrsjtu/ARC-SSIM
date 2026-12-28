# ARC-SW reproduction — stage 2

This directory records additional independent runs, a fixed-state threshold sweep, and the DrJohnson cross-scene experiment. The first-stage report and compact measurements are under [`../stage1/`](../stage1/). Model paths such as `output/playroom/{baseline,sw_b,sw_s}` refer to the original experiment host; those models are not included in this repository.

This is a historical workflow record. The commands below use the original machine's environment and output layout. For current installation and new runs, follow the [root README](../../README.md). For the final report's figures, tables and calculations, use the [report data index](../REPORT_DATA_INDEX.md).

## Environment and safety

The original host used the Conda environment `/root/autodl-tmp/arc_repro`, activated as follows:

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/arc_repro
```

The original workflow serialized training and fixed-workload runs on GPU 0. It wrote attempt logs under `logs/` and `results/*_raw/`; those directories are not included in the current Stage 2 snapshot. Compact per-run, per-view and aggregate CSVs remain in `results/`.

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

### Gradient reference initialization

The benchmark stores one Baseline gradient reference per view in `--reference-dir`. When Baseline `--rep 1` finds no reference, it saves the current gradient and immediately compares it with itself. A fresh run with the default five views therefore starts with five zero-error initialization rows. When a reference already exists and its recorded model PLY hash matches, the same call loads that reference and makes a new comparison. The safe wrapper starts with a new reference directory, so its 285 rows include five initialization rows and 280 comparisons with saved references. The five self-comparisons are not independent evidence of gradient agreement.

The archived `gradient_validation.csv` instead has nonzero errors in all five Baseline rep-1 rows. The original course package contains GPU snapshots for three attempts of that configuration. The five reference-hash sidecars have ZIP modification times between the archived modification times of the second attempt's two snapshots, and before the third attempt. Together with the historical report's post-measurement CSV-writing failure, this supports reference creation before a successful retry. It is a reconstruction from the script and archived metadata: the package omits the reference `.pt` tensors and threshold-attempt stdout. The sidecar hashes identify the PLY model, not the gradient file contents.

The report uses the archived comparisons with cached references. A fresh run's initialization rows should be distinguished from repeated Baseline comparisons when summarizing results; the archived rows should not be replaced by zeros to imitate a new run.

## DrJohnson cross-scene experiment

```bash
bash reproduction/stage2/scripts/run_drjohnson.sh
bash reproduction/stage2/scripts/evaluate_drjohnson.sh
bash reproduction/stage2/scripts/run_cross_scene_fixed_benchmark.sh
```

The fixed-state benchmark loads the common DrJohnson Baseline checkpoint and uses the same five camera indices and measurement settings for all modes. It is separate from each method's trained model and is used for controlled kernel comparisons.

## Full-training Amdahl measurements

The following commands are retained as execution history. They require `patches/train_backward_event_instrumentation.patch`, which is not included in this snapshot, together with the original raw measurement inputs. They cannot regenerate the Amdahl measurements from this checkout. The recorded results remain available in [`results/amdahl_analysis.csv`](results/amdahl_analysis.csv) and [`results/training_stage_profile.csv`](results/training_stage_profile.csv); see also [Archived workflow limits](../../README.md#archived-workflow-limits).

```bash
# Historical commands; the instrumentation patch is not included.
bash reproduction/stage2/scripts/run_amdahl_profiles.sh
python reproduction/stage2/scripts/analyze_amdahl.py --repo-root .
python reproduction/stage2/scripts/plot_stage2_final.py --stage-root reproduction/stage2
```

During the original measurements, the Amdahl wrapper temporarily applied that patch to capture backward CUDA Event intervals in a separate three-mode 7000-step run, then restored `train.py`. The normal repeated-run and DrJohnson training measurements did not use this instrumentation.

## Results

- Raw per-run training measurements: `results/repeated_runs.csv`
- Mean and between-run sample SD: `results/repeated_runs_summary.csv`
- Threshold timings and speedups: `results/threshold_ablation.csv`
- Per-view threshold data: `results/threshold_latency_by_view.csv`
- Gradient checks: `results/gradient_validation.csv` and `gradient_validation_summary.csv`
- DrJohnson metrics/timings: `results/cross_scene_benchmark.csv` and `cross_scene_quality.csv`
- Derived Amdahl analysis: `results/amdahl_analysis.csv`
- Measurement and analysis source: `scripts/`. Original per-attempt logs and telemetry under `logs/` are not included in this Stage 2 snapshot.
- Figures were generated with English labels as ≥300-DPI PNG and vector PDF under `figures/`; those rendered files are not included here. The corresponding compact CSVs remain in `results/`.

An `NA` denotes an unavailable measurement. No Nsight hardware-counter values are inferred where access is denied.

## Completed measurements

- Playroom formal training: 3 independent runs per method after including the verified phase-one run. E2E mean ± SD: Baseline 280.674 ± 1.082 s, SW-B 197.973 ± 1.046 s, SW-S 249.636 ± 2.961 s.
- Fixed-state Playroom threshold scan: all 9 requested thresholds for SW-B and SW-S, 3 processes, 5 fixed views, 20 warm-up and 50 timed backward passes per view. SW-B kernel/full-backward minima are threshold 16/12; SW-S minima are 28/32.
- DrJohnson: one 7000-step training per mode; 33 test views; fixed Baseline checkpoint benchmark uses three processes per mode.
- Amdahl: 7000 backward Event samples per mode. The temporary measurement hook was removed after the original run; the required patch is absent from this snapshot as noted above.
- The original run logs, GPU snapshots, utilization samples, failed attempts and worker-time accounting used `logs/` and `results/*_raw/`; these directories were not committed. The current records are [this stage's report](report.md), the [Stage 1 report](../stage1/report.md), and the [report data index](../REPORT_DATA_INDEX.md).
