# ARC-SW Stage 3: Fused SSIM

This stage evaluates upstream Fused SSIM as the only additional training optimization. ARC rasterizer, optimizer, densification, and the original loss coefficients remain unchanged. Stage 1 and Stage 2 artifacts are preserved.

## Completed measurements

- Audited the fixed Playroom SW-B checkpoint on five test views. SSIM forward plus backward accounts for 23.3% of the measured fixed training-like interval; details and the superseded timing attempt are recorded in `ssim_bottleneck_analysis.md`.
- Built the official Fused SSIM checkout in the existing PyTorch 2.1.1 / CUDA 12.1 environment without upgrading PyTorch or editing the upstream CUDA source.
- Compared original and fused SSIM outputs and image gradients on synthetic and saved Playroom/DrJohnson inputs. Numerical results, including the upstream variance clamp edge case, are in `results/ssim_correctness.csv`, `results/ssim_gradient_validation.csv`, and `fused_ssim_source_analysis.md`.
- Ran three-process CUDA Event microbenchmarks at four resolutions. Use `ssim_microbenchmark.csv` and files prefixed `ssim_microbenchmark_corrected_` under `results/`. Earlier uncorrected CSVs are retained for audit and are not valid for resolution-specific claims; large profiler traces are excluded from this repository.
- Completed 100-step smoke runs and a 2×2 Playroom factorial experiment with three independent 7,000-iteration runs per group. The measured data are in `results/factorial_ablation.csv`, `factorial_summary.csv`, `interaction_analysis.csv`, and `amdahl_analysis.csv`.
- Completed single-run DrJohnson training for Baseline, SW-B, and SW-B+Fused SSIM, rendered the same test split, and evaluated PSNR/SSIM/LPIPS. Results and same-checkpoint fixed-view kernel captures are summarized in `results/cross_scene_results.csv`.
- Completed a unified same-checkpoint component profile for all four Playroom factorial conditions, including isolated full-loss backward and separate rasterizer-kernel capture. The five-view summary is `results/factorial_fixed_summary.csv`.

## Environment and provenance

Follow the [root README installation and dataset setup](../../README.md) first, including the recursive submodules and single Conda solve. Run from the repository root in that same active environment with both CUDA architecture variables and `PLAYROOM_PATH` set. The measured environment was Python 3.11.6, PyTorch 2.1.1, CUDA runtime/toolkit 12.1, GCC 9.4 and an RTX 3080 Ti (CC 8.6).

The Fused SSIM upstream commit is `a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38`; ARC base commit is `1134887b6d0b25636a16a428efb16272fc9e8536`. See `environment_info.txt` and `commits.txt`. The experiment archive including the later 30k extension is present at `139292d967aed267697045339544f60207eed0c6`.

## Fresh factorial runs

The portable runner accepts `GROUP [RUN_ID] [ITERATIONS]`. Groups A/B/C/D select Baseline/Torch, SW-B/Torch, Baseline/Fused and SW-B/Fused internally. It records external training wall time, stdout and one-second GPU samples in `LOG_ROOT`, and checks each run’s model, log, timing, GPU samples and snapshots for collisions before starting. A failure can leave partial outputs. Retry with a fresh tag. On multi-GPU hosts, `nvidia-smi` samples all cards even when training sees only one.

Choose a new run tag once per complete attempt, then run the four groups sequentially for each of three separate processes per condition:

```bash
set -euo pipefail
export STAGE3_RUN_TAG="readme_$(date -u +%Y%m%dT%H%M%SZ)"
export OUTPUT_ROOT="$PWD/output/stage3/$STAGE3_RUN_TAG/models"
export LOG_ROOT="$PWD/output/stage3/$STAGE3_RUN_TAG/logs"
export BALANCE_THRESHOLD=8

# Optional 100-step checks, with separate *_smoke model names.
bash reproduction/stage3/scripts/smoke_factorial.sh

for rep in 1 2 3; do
  for group in A B C D; do
    bash reproduction/stage3/scripts/run_factorial_one.sh "$group" "run$rep" 7000
  done
done
```

For a single run, the corresponding invocation is `bash reproduction/stage3/scripts/run_factorial_one.sh A run1 7000`; it must use an unused model/log name. Every training process uses the original seed-0 initialization. Distinct run IDs label separate executions, not different seeds.

Render and evaluate the saved 7k models directly in the same environment:

```bash
for rep in 1 2 3; do
  for group in A B C D; do
    MODEL_PATH="$OUTPUT_ROOT/${group}_run${rep}"
    python render.py -m "$MODEL_PATH" --iteration 7000 --skip_train
    python metrics.py -m "$MODEL_PATH"
    test -s "$MODEL_PATH/results.json"
    test -s "$MODEL_PATH/per_view.json"
  done
done
```

Each model contains `training_timing.csv`, `training_loop_summary.csv`, `results.json` and `per_view.json`. Each runner log set includes `${GROUP}_${RUN_ID}_wall_time.txt` with `e2e_training_wall_s`, and `${GROUP}_${RUN_ID}_gpu_samples.csv`.

## SSIM validation and microbenchmark

Use fresh output names under the same run tag. The first command runs the synthetic correctness cases; saved render/ground-truth pairs can additionally be supplied using `--image-pair NAME RENDER GROUND_TRUTH`.

```bash
python reproduction/stage3/scripts/validate_fused_ssim.py \
  --output-dir "$PWD/output/stage3/$STAGE3_RUN_TAG/ssim_validation"

for rep in 1 2 3; do
  python reproduction/stage3/scripts/ssim_microbenchmark.py \
    --rep "$rep" --warmup 30 --measure 100 \
    --output "$PWD/output/stage3/$STAGE3_RUN_TAG/microbenchmark/rep${rep}.csv"
done
```

Each microbenchmark process writes its summary, raw timing samples, profiler CSV and separate traces. CUDA Event timing and profiler capture are separate passes. The synthetic-only validation command does not regenerate the archived saved-image cases unless those image pairs are supplied.

### Fresh validation and the report's archived results

The validation command checks the current installation with synthetic inputs and a default seed of `20261225`. Several input sizes differ from those used for the archived correctness results. Sizes below are height × width:

| Synthetic case | Current `validate_fused_ssim.py` | Archived `ssim_correctness.csv` |
| --- | --- | --- |
| Random pair | 63×71 | 64×71 |
| Identical random images | 63×71, reusing the random case | 19×23 |
| All-zero images | 47×59 | 41×53 |
| Constant pair, values 0.37 and 0.62 | 48×61 | 47×59 |
| Checkerboard | 65×67 | 63×67 |
| Boundary case | 31×37 | 31×37 |

The original course package's `reproducibility/scripts/stage3/validate_fused_ssim.py` sets `torch.manual_seed(20261221)` before constructing the historical cases. Its case definitions and successful `validate_fused_ssim_attempt2.log` match the archived correctness and gradient CSVs. The CSVs themselves do not contain a seed column. Replaying those fixtures requires the historical dimensions and random-draw order as well as the seed; the current script uses different fixtures. In particular, changing a constant image's dimensions changes the proportion of zero-padded boundary pixels and can change its mean SSIM.

The report's forward and gradient values come from [`ssim_correctness.csv`](results/ssim_correctness.csv) and [`ssim_gradient_validation.csv`](results/ssim_gradient_validation.csv). Fresh runs write `ssim_forward_correctness.csv` and `ssim_gradient_correctness.csv` in the chosen output directory. Both paths use FP32, `same` zero padding, full-image means and loss weight `lambda_dssim=0.2`; their scalar values should be interpreted with the corresponding input fixtures. The current script reports errors and finite-value flags without applying a universal numerical acceptance threshold.

The current finite-difference spot check uses epsilon `1e-3` on the 63×71 random case, at pixels `(1,31,35)` and `(0,0,0)` in `(channel,y,x)` order. The report uses the separate [`ssim_finite_difference_refined.csv`](results/ssim_finite_difference_refined.csv): epsilon `0.01`, a 64×71 random input and pixels `(1,32,35)` and `(0,0,0)`. Its historical procedure is recorded in [`audit_ssim_numerics.py`](scripts/audit_ssim_numerics.py), which also sets seed `20261221`. The audit consumes random values for a 19×23 identical-input case before generating its 64×71 finite-difference input; the historical main validator generates its 64×71 random pair first. The same seed therefore does not make these two random pairs identical. The audit also produced [`ssim_numerical_audit.csv`](results/ssim_numerical_audit.csv) for near-zero gradients and the constant-image FP64 comparison. It writes to fixed archive paths and refuses to replace existing files.

## Archived scripts and result files

Use the direct evaluation commands above instead of the older evaluation/profile wrappers that hardcode `/root/autodl-tmp/arc_repro`. The historical `aggregate_factorial_results.py` expects old log names under `reproduction/stage3/logs/`; it does not directly accept the new `LOG_ROOT` layout. Other historical aggregators/profile wrappers use fixed, already populated result paths. Their archived CSVs remain available for inspecting the reported summaries; they are not a portable fresh-output aggregation workflow as checked in.

For the portable 30k workflow and its CPU aggregation, see the [final extension README](../final_extension/README.md).

## Timing interpretation

- E2E time is the external wall time around one `train.py` invocation and includes initialization, training, test evaluation, and model save. The subsequent official render/metric pass is separate.
- Training loop wall time is measured inside the iteration loop and includes periodic evaluation and saving.
- Per-iteration CUDA Events time the stream from the start of render/loss processing through completion of autograd backward. Optimizer and densification are outside this interval.
- SSIM and rasterizer kernel timings are fixed-input measurements on saved checkpoints. They are not means over all changing training iterations.
- GPU memory is sampled by `nvidia-smi` at one-second intervals and can miss short-lived peaks.

## Output layout

- `scripts/`: validation, fixed-state measurement, smoke, training, evaluation, and historical aggregation.
- `patches/train_fused_ssim.diff`: integration diff against the ARC stage base.
- `results/`: archived CSV measurements and aggregated summaries.
- `environment_info.txt` and `commits.txt`: recorded software and source provenance.
- `../../third_party/fused-ssim/`: pinned upstream source submodule.
- New runs from the commands above: `output/stage3/$STAGE3_RUN_TAG/` at the repository root.

