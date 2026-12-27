# ARC-SSIM

**3D Gaussian Splatting Training Acceleration: ARC Reproduction and SSIM Operator Fusion**

This repository records an independent reproduction of ARC's software reductions (Baseline, SW-B and SW-S) and a Stage 3 integration of the upstream Fused SSIM operator. It does not introduce a new reduction or SSIM algorithm. The ARC rasterizer, 3DGS objective, optimizer and densification logic are kept from the pinned upstream code; Fused SSIM is an optional loss backend.

## Contents

- `train.py`: ARC mode is selected with `BW_IMPLEMENTATION`; SSIM is selected with `--ssim_backend torch|fused`.
- `submodules/diff-gaussian-rasterization`: DISTWAR rasterizer at `04ceb4d99cb5914cd0a3939793fe5693e961c6dd`.
- `submodules/simple-knn`: upstream simple-knn at `44f764299fa305faf6ec5ebd99939e0508331503`.
- `third_party/fused-ssim`: official Fused SSIM submodule pinned at `a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38`.
- `reproduction/stage1`, `stage2`, `stage3`: reports, scripts and lightweight CSV results. Large checkpoints, datasets, training outputs and profiler traces are excluded.
- [`reproduction/final_extension/`](reproduction/final_extension/README.md): Playroom 30k training, evaluation, logs, CSVs and selected images.
- `reproduction/MASTER_SUMMARY.md` and `reproduction/DATA_DICTIONARY.md`: cross-stage result index and field definitions.

The archived experiment files, including the 30k extension, are present at commit `139292d967aed267697045339544f60207eed0c6`. The commands below create new outputs; the reported measurements remain the archived observations.

## Tested environment

The recorded target is one NVIDIA RTX 3080 Ti (12 GiB, compute capability 8.6), Python 3.11.6, PyTorch 2.1.1, CUDA Toolkit 12.1, NumPy 1.26.4, MKL 2023.1.0 and GCC/G++ 9.4. The host driver in archived snapshots changed between Stage 1/2 and Stage 3; see each stage's `environment_info.txt`. Use Linux with a working NVIDIA driver, Conda and a CUDA 12.1-compatible C++ compiler. The environment file is `environment-stage3.yml`; the additional NumPy/MKL pins below retain the recorded versions.

## Install

Run these commands in Bash. Initialize nested dependencies, including the rasterizer's GLM submodule, before building the extensions:

```bash
set -eo pipefail
git clone https://github.com/zwrsjtu/ARC-SSIM.git
cd ARC-SSIM
git submodule update --init --recursive \
  submodules/diff-gaussian-rasterization \
  submodules/simple-knn \
  third_party/fused-ssim

conda env create -f environment-stage3.yml
conda activate arc_ssim_repro

# The YAML omits these recorded NumPy/MKL pins; matplotlib is used by plotting scripts.
conda install --override-channels -c pytorch -c nvidia -c conda-forge -c defaults \
  python=3.11.6 pytorch=2.1.1 torchvision=0.16.1 torchaudio=2.1.1 \
  pytorch-cuda=12.1 cuda-toolkit=12.1 numpy=1.26.4 mkl=2023.1.0 matplotlib

export CUDA_HOME="${CONDA_PREFIX}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib:${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export TORCH_CUDA_ARCH_LIST="8.6"
export CUDA_ARCHITECTURES="86"

# Build the pinned CUDA extensions for this GPU/toolchain.
python -m pip install --no-build-isolation submodules/diff-gaussian-rasterization
python -m pip install --no-build-isolation submodules/simple-knn
python -m pip install --no-build-isolation third_party/fused-ssim
```

`TORCH_CUDA_ARCH_LIST` is used by the PyTorch extensions; the pinned Fused SSIM build reads `CUDA_ARCHITECTURES`. The values above target the measured RTX 3080 Ti. Set both to the appropriate capability for a different GPU. Keep the environment and CUDA variables active for the commands below, and run from the repository root.

Do not use the regular 3DGS rasterizer in place of the pinned DISTWAR submodule. `SIBR_viewers` is an optional upstream viewer submodule and is not required for training, rendering or metric evaluation.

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

These commands run one new 7,000-step Playroom training per configuration with the same seed initialization, threshold and evaluation settings. Use a new output root for each complete attempt. For three separate runs per condition with external wall-time logs and GPU samples, use the [Stage 3 instructions](reproduction/stage3/README.md).

```bash
export OUT_ROOT="$PWD/output/readme_7k_$(date -u +%Y%m%dT%H%M%SZ)"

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

ARC modes are `0` Baseline, `1` SW-B Butterfly and `2` SW-S Serialized. SW-S can be run with `BW_IMPLEMENTATION=2` and its own new model directory. The program prints the active ARC mode, threshold, SSIM backend, GPU and software versions at startup.

Render the saved 7k models and compute official PSNR/SSIM/LPIPS on the same test split. Both rendering and metric evaluation use CUDA:

```bash
for group in A B C D; do
  MODEL_PATH="$OUT_ROOT/$group"
  python render.py -m "$MODEL_PATH" --iteration 7000 --skip_train
  python metrics.py -m "$MODEL_PATH"
  test -s "$MODEL_PATH/results.json"
  test -s "$MODEL_PATH/per_view.json"
done
```

`results.json` contains per-checkpoint means and `per_view.json` contains individual test-view scores. Training writes `training_timing.csv` and `training_loop_summary.csv` inside each model directory.

## Reproduction entry points

- [Stage 3](reproduction/stage3/README.md): portable factorial runner, direct rendering/evaluation, SSIM validation and separate-process microbenchmarks.
- [Playroom 30k](reproduction/final_extension/README.md): three sequential training conditions, 7k/15k/30k evaluation and CPU post-processing into new directories.
- Stage 2 threshold/gradient evidence: `reproduction/stage2/results/threshold_ablation.csv`, `threshold_latency_by_view.csv`, `gradient_validation.csv` and `gradient_validation_summary.csv`. The measurement implementation is `reproduction/stage2/scripts/fixed_backward_benchmark.py`.
- The saved Fused SSIM integration patch is `reproduction/stage3/patches/train_fused_ssim.diff`.

### Archived workflow limits

The new-run paths above avoid the following unresolved legacy-script issues:

- Stage 1 wrappers still calculate the repository root for their old directory layout and refer to `reproduction/scripts/`. Use the direct training/render/metric commands above; changing the ARC mode selects the corresponding implementation.
- The Stage 2 Amdahl runner requires `reproduction/stage2/patches/train_backward_event_instrumentation.patch`, which is not included in this snapshot. Its archived CSVs are available, but that runner cannot regenerate them as checked in.
- Stage 2's original threshold wrapper writes to fixed archived result paths. Its `run_threshold_sweep_safe.sh` alternative currently reads a local variable before assignment under `set -u`; it also needs a code fix before use. Neither is presented here as a ready-to-run fresh-output workflow.
- Some Stage 3 evaluation/profile wrappers hardcode `/root/autodl-tmp/arc_repro`, and the historical aggregators expect old log names and fixed result paths. Use the commands in the Stage 3 README for new measurements.

These documentation recipes were checked against the current interfaces and archived evidence. A clean-environment GPU rerun was not performed for this README update.

## Results

The reports and compact CSVs are under `reproduction/`. The Stage 3 Playroom factorial experiment has three independent runs per condition. Its recorded E2E means are 308.767 s (A), 221.675 s (B), 255.565 s (C) and 179.000 s (D); D achieves a 1.725× speedup over A and 1.238× over B. These values are historical measurements on the stated RTX 3080 Ti environment, not guarantees for another machine. Source CSVs state the sample count, measurement range and standard deviation type.

The final extension adds one seed-0 Playroom 30,000-step run each for Baseline, ARC-SW-B and ARC-SW-B + Fused SSIM. Same-batch E2E times are 1481.458 s, 1158.330 s and 975.539 s; the combined run achieves a 1.519× speedup over Baseline and 1.187× over ARC-SW-B. These are single-run long-horizon observations, separate from the Stage 3 7,000-step three-run means. Full data, logs, scripts and limitations are in `reproduction/final_extension/`.

## Attribution and citations

- ARC software reduction and paper: the original authors' contribution. ARC paper, ASPLOS 2025, DOI <https://doi.org/10.1145/3669940.3707238>.
- DISTWAR code base: <https://github.com/Accelsnow/gaussian-splatting-distwar>.
- DISTWAR preprint: <https://arxiv.org/abs/2401.05345>.
- 3D Gaussian Splatting: <https://doi.org/10.1145/3592433>.
- Taming 3DGS: <https://doi.org/10.1145/3680528.3687694>.
- Fused SSIM implementation: <https://github.com/rahul-goel/fused-ssim> (upstream source and license are in the pinned submodule).

The personal work in this repository is the independent reproduction, Stage 3 loss-backend integration, correctness checks, controlled performance measurements, and analysis. The ARC, Fused SSIM, 3DGS and PyTorch algorithms remain attributed to their respective authors. The upstream 3DGS license remains in `LICENSE.md`; third-party licenses are present in the corresponding submodules.

