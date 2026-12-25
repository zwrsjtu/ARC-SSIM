# Final extension experiments

This folder contains the Stage 3-only Playroom 30k long-horizon extension. No Fused Adam, ARC-Hybrid or other optimization is included.

## Status

The three 30k runs, 7k/15k/30k rendering and official metrics evaluation are complete. The training runners refuse to replace existing output directories. Large PLYs and TensorBoard event files remain under ignored `output/final_extension/`; lightweight CSVs, selected original PNGs, logs, commands and the report are preserved here.

## Commands

Use the existing dataset and `arc_repro` environment:

```bash
export PLAYROOM_PATH=/path/to/tandt_db/db/playroom
export TORCH_CUDA_ARCH_LIST=8.6
bash reproduction/final_extension/scripts/run_playroom_30k.sh
bash reproduction/final_extension/scripts/evaluate_playroom_30k.sh
```

The training runner executes Baseline/Torch, SW-B/Torch and SW-B/Fused sequentially from scratch at 30,000 iterations. It evaluates and saves at 7,000, 15,000 and 30,000 steps and writes six coarse 5k timing rows per run.

The CPU post-processing scripts need the recorded Python/TensorBoard/Pillow packages but do not import or call CUDA:

```bash
CUDA_VISIBLE_DEVICES="" python reproduction/final_extension/scripts/aggregate_long_training.py
CUDA_VISIBLE_DEVICES="" python reproduction/final_extension/scripts/collect_final_images.py
```

The aggregator refuses to replace derived CSVs unless `--overwrite` is passed. Image selection refuses to replace its existing output directory.

## Results

See [`final_extension_report.md`](final_extension_report.md). Results and definitions are in `results/`; exact invocations are in `commands.md`; environment in `environment_info.txt`; source timing-only patch in `patches/`; run and evaluation logs plus one-second GPU samples are in `logs/`. The selected images are unchanged source PNGs under `images/playroom_30k/`, indexed by `image_manifest.csv`.
