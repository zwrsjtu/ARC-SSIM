# ARC-SW Stage 3: Fused SSIM

This stage evaluates upstream Fused SSIM as the only additional training optimization. ARC rasterizer, optimizer, densification, and the original loss coefficients remain unchanged. Stage 1 and Stage 2 artifacts are preserved.

## Completed

- Audited the fixed Playroom SW-B checkpoint on five test views. SSIM forward plus backward accounts for 23.3% of the measured fixed training-like interval; details and the superseded timing attempt are recorded in `ssim_bottleneck_analysis.md`.
- Built the official Fused SSIM checkout in the existing PyTorch 2.1.1 / CUDA 12.1 environment without upgrading PyTorch or editing the upstream CUDA source.
- Compared original and fused SSIM outputs and image gradients on synthetic and saved Playroom/DrJohnson inputs. Numerical results, including the upstream variance clamp edge case, are in `results/ssim_correctness.csv`, `results/ssim_gradient_validation.csv`, and `fused_ssim_source_analysis.md`.
- Ran three-process CUDA Event microbenchmarks at four resolutions; raw events, process summaries, profiler traces, and logs are under `results/` and `logs/`. Use `ssim_microbenchmark.csv` and files prefixed `ssim_microbenchmark_corrected_`. Earlier uncorrected files are retained for audit and are not valid for resolution-specific claims.
- Completed 100-step smoke runs and a 2×2 Playroom factorial experiment with three independent 7,000-iteration runs per group. The measured data are in `results/factorial_ablation.csv`, `factorial_summary.csv`, `interaction_analysis.csv`, and `amdahl_analysis.csv`.
- Completed single-run DrJohnson training for Baseline, SW-B, and SW-B+Fused SSIM, rendered the same test split, and evaluated PSNR/SSIM/LPIPS. Results and same-checkpoint fixed-view kernel captures are summarized in `results/cross_scene_results.csv`.
- Completed a unified same-checkpoint component profile for all four Playroom factorial conditions, including isolated full-loss backward and separate rasterizer-kernel capture. The five-view summary is `results/factorial_fixed_summary.csv`.

## Environment and provenance

Use the `arc_ssim_repro` environment described by `environment-stage3.yml`. The measured environment was Python 3.11.6, PyTorch 2.1.1, CUDA runtime/toolkit 12.1, GCC 9.4 and an RTX 3080 Ti (CC 8.6). The Fused SSIM upstream commit is `a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38`; ARC base commit is `1134887b6d0b25636a16a428efb16272fc9e8536`. See `environment_info.txt` and `commits.txt`.

## Safe run scripts

All scripts use new output names and refuse to replace existing artifacts.

```bash
reproduction/stage3/scripts/smoke_factorial.sh
reproduction/stage3/scripts/run_factorial_one.sh A 0 torch 1
reproduction/stage3/scripts/run_factorial_one.sh B 1 torch 1
reproduction/stage3/scripts/run_factorial_one.sh C 0 fused 1
reproduction/stage3/scripts/run_factorial_one.sh D 1 fused 1
```

The full repeated runs, evaluation, source/benchmark commands, and their actual logs are documented in `stage3_report.md` and `logs/`. For a new run, select a new run ID and output directory. The timing integration is isolated in `patches/train_fused_ssim.diff`.

## Timing interpretation

- E2E time is the external wall time around one `train.py` invocation and includes initialization, training, test evaluation, and model save.
- Training loop wall time is measured inside the iteration loop and includes periodic evaluation and saving.
- Per-iteration CUDA Events time the stream from the start of render/loss processing through completion of autograd backward. Optimizer and densification are outside this interval.
- SSIM and rasterizer kernel timings are fixed-input measurements on saved checkpoints. They are not means over all changing training iterations.
- GPU memory is sampled by `nvidia-smi` at one-second intervals and can miss short-lived peaks.

## Output layout

- `scripts/`: validation, fixed-state measurement, smoke, training, evaluation, and aggregation.
- `scripts/profile_factorial_fixed.sh` and `scripts/aggregate_fixed_factorial.py`: fixed-model component measurement and CPU-only summary.
- `patches/`: integration diff against the ARC stage base.
- `logs/`: exact command lines, install/build messages, per-run training/evaluation output, profiler output, and sampled GPU state.
- `results/`: original CSV measurements and CPU-aggregated summaries.
- `vendor/fused-ssim/`: exact upstream source checkout. Its ignored build directory is environment cache, not experiment data.
