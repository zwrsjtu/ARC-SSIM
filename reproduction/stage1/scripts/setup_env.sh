#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENV_PREFIX="${ENV_PREFIX:-/root/autodl-tmp/arc_repro}"
CONDA_EXE="${CONDA_EXE:-/root/miniconda3/bin/conda}"
MAMBA_EXE="${MAMBA_EXE:-/root/autodl-tmp/tools/bin/micromamba}"
export CONDA_ALWAYS_YES=true
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-/root/autodl-tmp/conda_pkgs}"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/root/autodl-tmp/mamba_root}"
# Limit parallel downloads because the NVIDIA package CDN is closing large TLS
# streams on this host; keep retries local to this setup process.
export MAMBA_DOWNLOAD_THREADS="${MAMBA_DOWNLOAD_THREADS:-1}"
export MAMBA_REMOTE_MAX_RETRIES="${MAMBA_REMOTE_MAX_RETRIES:-12}"
export MAMBA_REMOTE_CONNECT_TIMEOUT_SECS="${MAMBA_REMOTE_CONNECT_TIMEOUT_SECS:-30}"
mkdir -p "$CONDA_PKGS_DIRS" "$MAMBA_ROOT_PREFIX" "$ROOT/reproduction/logs"
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  if [[ -x "$MAMBA_EXE" ]]; then
    "$MAMBA_EXE" create --yes --prefix "$ENV_PREFIX" \
      --file "$ROOT/reproduction/arc_repro_environment.yml" --no-rc --override-channels \
      --channel https://conda.anaconda.org/pytorch \
      --channel https://conda.anaconda.org/nvidia \
      --channel https://conda.anaconda.org/conda-forge \
      --channel https://repo.anaconda.com/pkgs/main
  else
    "$CONDA_EXE" create --yes --prefix "$ENV_PREFIX" --override-channels \
      --channel https://conda.anaconda.org/pytorch \
      --channel https://conda.anaconda.org/nvidia \
      --channel https://conda.anaconda.org/conda-forge \
      --channel https://repo.anaconda.com/pkgs/main \
      --file "$ROOT/reproduction/conda_specs.txt"
  fi
fi
set +u
source /root/miniconda3/etc/profile.d/conda.sh
conda activate "$ENV_PREFIX"
set -u
if [[ -x "$MAMBA_EXE" ]]; then
  "$MAMBA_EXE" install --yes --prefix "$ENV_PREFIX" --no-rc --override-channels \
    --channel https://conda.anaconda.org/pytorch \
    --channel https://conda.anaconda.org/nvidia \
    --channel https://conda.anaconda.org/conda-forge \
    --channel https://repo.anaconda.com/pkgs/main \
    cuda-version=12.1 cuda-compiler=12.1 cuda-nvcc=12.1 \
    pytorch=2.1.1 torchvision=0.16.1 torchaudio=2.1.1 pytorch-cuda=12.1 \
    mkl=2023.1.0 numpy=1.26.4 \
    2>&1 | tee "$ROOT/reproduction/logs/pin_cuda_toolkit.log"
else
  "$CONDA_EXE" install --yes --prefix "$ENV_PREFIX" --override-channels \
    --channel https://conda.anaconda.org/pytorch \
    --channel https://conda.anaconda.org/nvidia \
    --channel https://conda.anaconda.org/conda-forge \
    --channel https://repo.anaconda.com/pkgs/main \
    cuda-version=12.1 cuda-compiler=12.1 cuda-nvcc=12.1 \
    pytorch=2.1.1 torchvision=0.16.1 torchaudio=2.1.1 pytorch-cuda=12.1 \
    mkl=2023.1.0 numpy=1.26.4 \
    2>&1 | tee "$ROOT/reproduction/logs/pin_cuda_toolkit.log"
fi
export CC="/usr/bin/gcc"
export CXX="/usr/bin/g++"
export CUDA_HOME="$ENV_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="8.6"
export MAX_JOBS="4"
/usr/bin/gcc --version | head -1 | tee "$ROOT/reproduction/logs/gcc_env.txt"
/usr/bin/g++ --version | head -1 | tee "$ROOT/reproduction/logs/gxx_env.txt"
nvcc --version | tee "$ROOT/reproduction/logs/nvcc_env.txt"
python - <<'PYCODE2'
import subprocess, torch
nvcc = subprocess.check_output(['nvcc', '--version'], text=True)
if 'release 12.1' not in nvcc:
    raise SystemExit('Expected CUDA Toolkit/nvcc 12.1 in arc_repro, got: ' + nvcc)
if torch.version.cuda != '12.1':
    raise SystemExit(f'Expected PyTorch CUDA 12.1 runtime, got {torch.version.cuda}')
print('CUDA Toolkit and PyTorch CUDA runtime both report 12.1')
PYCODE2
python -m pip install --no-build-isolation -v "$ROOT/submodules/diff-gaussian-rasterization" 2>&1 | tee "$ROOT/reproduction/logs/build_diff_gaussian_rasterization.log"
python -m pip install --no-build-isolation -v "$ROOT/submodules/simple-knn" 2>&1 | tee "$ROOT/reproduction/logs/build_simple_knn.log"
python - <<'PYCODE'
import torch
import diff_gaussian_rasterization
import simple_knn._C
print('torch', torch.__version__, 'runtime CUDA', torch.version.cuda)
print('cuda available', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device', torch.cuda.get_device_name(0))
    print('capability', torch.cuda.get_device_capability(0))
    x = torch.randn((4096, 4096), device='cuda')
    y = x @ x
    torch.cuda.synchronize()
    print('CUDA tensor op finite', bool(torch.isfinite(y).all()), 'shape', tuple(y.shape))
print('diff_gaussian_rasterization import OK')
print('simple_knn._C import OK')
PYCODE
conda env export --no-builds --prefix "$ENV_PREFIX" > "$ROOT/reproduction/logs/environment_export.yml"
python -m pip freeze > "$ROOT/reproduction/logs/pip_freeze.txt"
"$CONDA_EXE" list --explicit --prefix "$ENV_PREFIX" > "$ROOT/reproduction/logs/conda_explicit.txt"
