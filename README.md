# ARC-SSIM

**3D Gaussian Splatting Training Acceleration: ARC Reproduction and SSIM Operator Fusion**

This repository records an independent reproduction of ARC's software reductions (Baseline, SW-B and SW-S) and a Stage 3 integration of the upstream Fused SSIM operator. It does not introduce a new reduction or SSIM algorithm. The ARC rasterizer, 3DGS objective, optimizer and densification logic are kept from the pinned upstream code; Fused SSIM is an optional loss backend.

## Contents

- `train.py`: ARC mode is selected with `BW_IMPLEMENTATION`; SSIM is selected with `--ssim_backend torch|fused`.
- `submodules/diff-gaussian-rasterization`: DISTWAR rasterizer at `04ceb4d99cb5914cd0a3939793fe5693e961c6dd`.
- `submodules/simple-knn`: upstream simple-knn at `44f764299fa305faf6ec5ebd99939e0508331503`.
- `third_party/fused-ssim`: official Fused SSIM submodule pinned at `a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38`.
- `reproduction/stage1`, `stage2`, `stage3`: reports, scripts and lightweight CSV results. Large checkpoints, datasets, training outputs and profiler traces are excluded.
- `reproduction/MASTER_SUMMARY.md` and `DATA_DICTIONARY.md`: cross-stage result index and field definitions.

## Tested environment

The recorded target is one NVIDIA RTX 3080 Ti (12 GiB, compute capability 8.6), Python 3.11.6, PyTorch 2.1.1, CUDA Toolkit 12.1 and GCC/G++ 9.4. The host driver in archived snapshots changed between Stage 1/2 and Stage 3; see each stage's `environment_info.txt`. The conda environment used for the Stage 3 experiments is described by `environment-stage3.yml`.

## Install

Clone all code dependencies before creating the environment:

```bash
git clone https://github.com/zwrsjtu/ARC-SSIM.git
cd ARC-SSIM
git submodule update --init \
  submodules/diff-gaussian-rasterization \
  submodules/simple-knn \
  third_party/fused-ssim

conda env create -f environment-stage3.yml
conda activate arc_ssim_repro

export CUDA_HOME="${CONDA_PREFIX}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib:${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export TORCH_CUDA_ARCH_LIST="8.6"

# Build the pinned CUDA extensions for this GPU/toolchain.
pip install --no-build-isolation submodules/diff-gaussian-rasterization
pip install --no-build-isolation submodules/simple-knn
pip install --no-build-isolation third_party/fused-ssim
```

Do not use the regular 3DGS rasterizer in place of the pinned DISTWAR submodule.
`SIBR_viewers` is an optional upstream viewer submodule and is not required for the training/render/metric commands in this repository.

## Dataset

Use the Deep Blending `tandt_db.zip` dataset from the original 3DGS project:

<https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip>

Download and extract it outside this repository. Set the scene directories in the shell; no AutoDL-specific absolute path is assumed here:

```bash
export DATA_ROOT=/path/to/tandt_db/db
export PLAYROOM_PATH="$DATA_ROOT/playroom"
export DRJOHNSON_PATH="$DATA_ROOT/drjohnson"
test -f "$PLAYROOM_PATH/sparse/0/cameras.bin"
test -f "$DRJOHNSON_PATH/sparse/0/cameras.bin"
```

## Four Stage 3 factorial configurations

All four commands use the same 7,000-step Playroom workload, seed initialization, threshold and evaluation settings. Set `OUT_ROOT` to a new, empty output directory before running each command.

```bash
export OUT_ROOT=output/stage3/factorial

# A — Baseline + original PyTorch SSIM
BW_IMPLEMENTATION=0 BALANCE_THRESHOLD=8 python train.py -s "$PLAYROOM_PATH" -m "$OUT_ROOT/A" \
  --iterations 7000 --test_iterations 7000 --save_iterations 7000 --eval --data_device cpu --ssim_backend torch

# B — ARC-SW-B + original PyTorch SSIM
BW_IMPLEMENTATION=1 BALANCE_THRESHOLD=8 python train.py -s "$PLAYROOM_PATH" -m "$OUT_ROOT/B" \
  --iterations 7000 --test_iterations 7000 --save_iterations 7000 --eval --data_device cpu --ssim_backend torch

# C — Baseline + Fused SSIM
BW_IMPLEMENTATION=0 BALANCE_THRESHOLD=8 python train.py -s "$PLAYROOM_PATH" -m "$OUT_ROOT/C" \
  --iterations 7000 --test_iterations 7000 --save_iterations 7000 --eval --data_device cpu --ssim_backend fused

# D — ARC-SW-B + Fused SSIM
BW_IMPLEMENTATION=1 BALANCE_THRESHOLD=8 python train.py -s "$PLAYROOM_PATH" -m "$OUT_ROOT/D" \
  --iterations 7000 --test_iterations 7000 --save_iterations 7000 --eval --data_device cpu --ssim_backend fused
```

ARC modes are `0` Baseline, `1` SW-B Butterfly and `2` SW-S Serialized. SW-S can be run by setting `BW_IMPLEMENTATION=2`. The program prints the active ARC mode, threshold, SSIM backend, GPU and software versions at startup.

For official rendering and metric evaluation of a saved model:

```bash
python render.py -m "$MODEL_PATH" --skip_train
python metrics.py -m "$MODEL_PATH"
```

## Reproduction scripts

- Stage 1 environment/data/training/evaluation: `reproduction/stage1/scripts/`.
- Stage 2 repeat, fixed-backward threshold sweep and Amdahl analysis: `reproduction/stage2/scripts/`; run with the environment active and set `SCENE_PATH`, `MODEL_PATH` and output locations where the script supports them.
- Stage 3 SSIM correctness, microbenchmark, factorial run, fixed-workload measurement and aggregation: `reproduction/stage3/scripts/`.
- The saved integration patch is `reproduction/stage3/patches/train_fused_ssim.diff`.

For the Stage 3 SSIM microbenchmark, each process is an independent replicate:

```bash
python reproduction/stage3/scripts/ssim_microbenchmark.py --rep 1 --warmup 30 --measure 100 --output /tmp/ssim_rep1.csv
```

Use distinct `--rep` and `--output` for each process. Timing samples use CUDA Events; profiler collection is a separate pass. Fixed-checkpoint kernel measurements are not averages over a changing 7,000-step training trajectory.

## Results

The reports and compact CSVs are under `reproduction/`. The Stage 3 Playroom factorial experiment has three independent runs per condition. Its recorded E2E means are 308.767 s (A), 221.675 s (B), 255.565 s (C) and 179.000 s (D); D/A is 1.725× and D/B is 1.238×. These values are historical measurements on the stated RTX 3080 Ti environment, not guarantees for another machine. Source CSVs state the sample count, measurement range and standard deviation type.

The final extension adds one seed-0 Playroom 30,000-step run each for Baseline, ARC-SW-B and ARC-SW-B + Fused SSIM. Same-batch E2E times are 1481.458 s, 1158.330 s and 975.539 s; the combined run is 1.519× Baseline and 1.187× ARC-SW-B. These are single-run long-horizon observations, separate from the Stage 3 7,000-step three-run means. Full data, logs, scripts and limitations are in `reproduction/final_extension/`.

## Attribution and citations

- ARC software reduction and paper: the original authors' contribution. ARC paper, ASPLOS 2025, DOI <https://doi.org/10.1145/3669940.3707238>.
- DISTWAR code base: <https://github.com/Accelsnow/gaussian-splatting-distwar>.
- DISTWAR preprint: <https://arxiv.org/abs/2401.05345>.
- 3D Gaussian Splatting: <https://doi.org/10.1145/3592433>.
- Taming 3DGS: <https://doi.org/10.1145/3680528.3687694>.
- Fused SSIM implementation: <https://github.com/rahul-goel/fused-ssim> (upstream source and license are in the pinned submodule).

The personal work in this repository is the independent reproduction, Stage 3 loss-backend integration, correctness checks, controlled performance measurements, and analysis. The ARC, Fused SSIM, 3DGS and PyTorch algorithms remain attributed to their respective authors. The upstream 3DGS license remains in `LICENSE.md`; third-party licenses are present in the corresponding submodules.
