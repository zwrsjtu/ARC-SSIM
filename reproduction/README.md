# Reproduction records

This directory contains the Stage 1–3 source notes and measurements, together with the Playroom 30k extension. The extension includes archived training and evaluation logs and GPU snapshots. Datasets, PLY models, optimizer checkpoints, raw TensorBoard event files and the incomplete Stage 4 attempt are excluded.

The [final report data index](REPORT_DATA_INDEX.md) maps report sections and figures to the current CSV paths and calculation methods. For new runs, use the [root README](../README.md), [Stage 3 README](stage3/README.md) and [30k README](final_extension/README.md).

## Stage 1

`stage1/report.md` records the original ARC software reproduction. Training and evaluation scripts are in `stage1/scripts/`; per-run summary and profiler CSVs are in `stage1/results/`.

## Stage 2

`stage2/report.md` and `stage2/source_analysis.md` cover repeated Playroom experiments, fixed-workload threshold scan, DrJohnson validation, gradient comparisons and Amdahl analysis. The fixed-backward benchmark is `stage2/scripts/fixed_backward_benchmark.py`; `stage2/scripts/run_threshold_sweep.sh` orchestrates the threshold measurements. The original large gradient-reference tensors are intentionally excluded; their reported errors and compact CSVs remain.

## Stage 3

`stage3/stage3_report.md` documents the SSIM bottleneck audit, Fused SSIM integration, numerical checks, 2×2 Playroom factorial experiment and DrJohnson experiment. The upstream Fused SSIM source is a pinned Git submodule at `../third_party/fused-ssim`. The exact integration patch is `stage3/patches/train_fused_ssim.diff`.

The portable factorial runner accepts a group, run ID and iteration count:

```bash
export PLAYROOM_PATH=/path/to/tandt_db/db/playroom
reproduction/stage3/scripts/smoke_factorial.sh
reproduction/stage3/scripts/run_factorial_one.sh D run1 7000
```

The factorial runner refuses to overwrite existing outputs. It writes ignored model, timing, command and GPU-sampling artifacts under `output/`. For Stage 3's original three-run experiment, set a distinct run ID for each run and use the same seed and options for all four groups.

Additional files at this level include the source excerpts, personal-contribution statement, references, cross-stage summary and CSV data dictionary.

## Playroom 30k extension

[final_extension/](final_extension/README.md) contains one 30,000-step run each for Baseline, ARC-SW-B and ARC-SW-B + Fused SSIM. Its CSV results, selected images and [archived logs](final_extension/logs/) are kept together. These are single-run observations from a separate batch, not additional repetitions of the Stage 3 7k factorial experiment.

## Measurements and omissions

Stage 2 E2E training repetitions, Stage 2 fixed-checkpoint profiler captures, Stage 3 SSIM microbenchmarks, Stage 3 fixed-checkpoint component measurements, Stage 3 end-to-end factorial training and the 30k extension are separate measurement scopes. See each CSV's `scope`, run count and SD columns before comparing values.

The original course package includes Stage 1–3 logs, profiler CSV summaries and raw CUDA Event latency samples. Its `missing_materials.md` states that Chrome profiler trace JSON files were not copied into the package; full Chrome traces are absent from both the supplied package and this repository. The 30k extension includes its archived logs under `final_extension/logs/` and extracted TensorBoard scalar values under `final_extension/results/`.
