# Final extension experiments

This folder contains the Stage 3-only Playroom 30k long-horizon extension. No Fused Adam, ARC-Hybrid or other optimization is included.

## Recorded experiment

The three 30k runs, 7k/15k/30k rendering and official metrics evaluation are complete in the archived experiment. There is one seed-0 run per method, so the 30k results have no between-run standard deviation. Large PLYs and TensorBoard event files are excluded from the repository and the lightweight extension package; CSVs, selected original PNGs, logs, commands and the report are preserved here.

The extension files are present in repository commit `139292d967aed267697045339544f60207eed0c6`. Existing `results/` and `images/playroom_30k/` are archived outputs.

## Train and evaluate a new run

First follow the [root README installation and dataset setup](../../README.md). Run from the repository root in the same Bash session, keeping the environment, CUDA architecture variables and `PLAYROOM_PATH` from the root README.

```bash
set -euo pipefail
: "${PLAYROOM_PATH:?Set PLAYROOM_PATH as in the root README}"
: "${TORCH_CUDA_ARCH_LIST:?Set the PyTorch architecture}"
: "${CUDA_ARCHITECTURES:?Set the Fused SSIM architecture}"
export BALANCE_THRESHOLD=8
export LONG_RUN_TAG="readme_$(date -u +%Y%m%dT%H%M%SZ)"
export LONG_OUTPUT_ROOT="$PWD/output/final_extension/$LONG_RUN_TAG/models"
export LONG_LOG_ROOT="$PWD/output/final_extension/$LONG_RUN_TAG/logs"

bash reproduction/final_extension/scripts/run_playroom_30k.sh
bash reproduction/final_extension/scripts/evaluate_playroom_30k.sh
```

Use a new tag for each attempt. Training checks each method’s model and log destinations before starting it. Evaluation checks all nine checkpoint files, model configurations and output destinations before rendering. Both runners check GPU logs and snapshots. Failed commands may leave partial outputs. Keep those for diagnosis and retry with fresh destinations.

Training executes Baseline/Torch, SW-B/Torch and SW-B/Fused sequentially from scratch at 30,000 iterations. It tests and saves at 7,000, 15,000 and 30,000 steps and writes six coarse 5k timing rows per run. The final 30k save is appended by `train.py`. The evaluation script renders all three checkpoints and then runs the official CUDA-based PSNR/SSIM/LPIPS evaluation. Its combined render/metric wall time is recorded separately from training E2E time.

## CPU post-processing of those new outputs

Run this after training and official evaluation have finished. The scripts use the completed models' timing files, TensorBoard events, metrics and renders. They need TensorBoard/Pillow but do not perform CUDA work. The archived lightweight package alone does not contain all inputs needed to regenerate these files.

```bash
export LONG_POST_ROOT="$PWD/reproduction/final_extension/reruns/$LONG_RUN_TAG"

CUDA_VISIBLE_DEVICES="" python reproduction/final_extension/scripts/aggregate_long_training.py \
  --run-root "$LONG_OUTPUT_ROOT" --log-root "$LONG_LOG_ROOT" \
  --out "$LONG_POST_ROOT/results"

CUDA_VISIBLE_DEVICES="" python reproduction/final_extension/scripts/collect_final_images.py \
  --run-root "$LONG_OUTPUT_ROOT" --out "$LONG_POST_ROOT/images"
```

Keep `LONG_POST_ROOT` as an **absolute path inside `reproduction/final_extension/`**: the image collector records package-relative paths and requires that relationship. Use a new tag so these commands leave the committed CSVs and selected images intact. The aggregator refuses to replace derived CSVs unless `--overwrite` is explicitly passed; image selection refuses any nonempty destination. This workflow uses fresh destinations and requires neither override.

Aggregation assumes the recorded Playroom setup (threshold 8, 1264×832, seed 0). Keep all three runs, including the nine checkpoint PLYs, render directories, training logs, GPU samples, TensorBoard events and metric JSONs. The aggregator validates these inputs before writing run, interval, quality, per-view, scalar and per-iteration CSVs under `$LONG_POST_ROOT/results`. Approximate elapsed time is left blank if tqdm did not log the exact evaluation step.

The image collector selects low/median/high Baseline-PSNR views from the new 30k evaluation, copies unchanged PNGs and writes a new `image_manifest.csv`. Selected camera IDs may differ from the archived experiment.

## Results and provenance

See [`final_extension_report.md`](final_extension_report.md). Archived results and definitions are in `results/` and `DATA_DICTIONARY.md`; original invocations are in `commands.md`; environment in `environment_info.txt`; the source timing patch in `patches/`; run/evaluation logs and one-second GPU samples in `logs/`. Selected source PNGs are under `images/playroom_30k/`, indexed by `image_manifest.csv`.

`commands.md` preserves the original machine's paths as an execution record. Use the environment and new-output commands in this README for a new run.

