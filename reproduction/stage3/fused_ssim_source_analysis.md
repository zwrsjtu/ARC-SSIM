# Fused SSIM Source Analysis

## Scope and sources

The only new training optimization in this stage is the official Fused SSIM operator. The ARC rasterizer, optimizer, densification, and the rest of Taming 3DGS are not imported or changed.

- Taming 3DGS paper: https://arxiv.org/abs/2406.15643, §4.2.
- Taming 3DGS code: https://github.com/humansensinglab/taming-3dgs.
- Fused SSIM upstream code: https://github.com/rahul-goel/fused-ssim, checkout `a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38`.
- ARC loss source: `utils/loss_utils.py`.
- ARC integration: `train.py`, `calculate_ssim()` and `training()`.
- Upstream operator wrapper: [`third_party/fused-ssim/fused_ssim/__init__.py`](https://github.com/rahul-goel/fused-ssim/blob/a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38/fused_ssim/__init__.py).
- Upstream CUDA implementation: [`third_party/fused-ssim/ssim.cu`](https://github.com/rahul-goel/fused-ssim/blob/a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38/ssim.cu).

Taming 3DGS describes using separable horizontal and vertical 1D Gaussian convolutions and a fused SSIM evaluation. This stage adopts that loss operator only; its densification, optimizer, rasterizer, and other training changes are out of scope.

## Original 3DGS SSIM

`utils/loss_utils.py:23–30` creates a normalized 11-tap Gaussian vector with sigma 1.5 and its 2D outer product. `ssim()` and `_ssim()` at lines 33–63 apply grouped 11×11 `conv2d` with `padding=5`, which is zero padding, to the inputs, their squares, and their product. The code then forms local means, variances, and covariance, evaluates SSIM using `C1=0.01²` and `C2=0.03²`, and returns the mean across channels and pixels when `size_average=True`.

For the 3DGS training loss, the scalar remains:

```text
L = (1 - lambda_dssim) * mean(abs(render - target))
  + lambda_dssim * (1 - mean(SSIM_map))
```

The implementation uses FP32 RGB tensors. The ground-truth image is normalized to `[0,1]` and does not require gradients. Both loss backends receive the same rendered image without an additional upper clamp; rendered values can exceed 1.

## Fused SSIM implementation

`FusedSSIMMap.forward()` in upstream `fused_ssim/__init__.py:19–39` calls the CUDA forward operation and saves the inputs plus three local partial derivatives. `fused_ssim()` at lines 71–79 uses the same C1/C2 constants, accepts NCHW, defaults to `padding="same"`, and returns `map.mean()`. ARC's CHW render is passed as an `unsqueeze(0)` view; no explicit dtype conversion, clone, or input range change is added. The target is the second image, and upstream backward returns a gradient only for the first image, matching this training use.

In `ssim.cu`, the source-level details are:

- Lines 12–24 store the symmetric 11 coefficients in constant memory. They correspond to the 11-tap sigma-1.5 Gaussian used by the original loss.
- `BLOCK_X/BLOCK_Y` at lines 29–30 are 16×16. `fusedssimCUDA` begins at line 62.
- Lines 82–86 allocate shared `sTile[26][26][2]` for the RGB-channel pair currently processed and `xconv[26][16][5]` for horizontal partial values of `x`, `x²`, `y`, `y²`, and `xy`.
- Lines 88–207 load a tile plus five-pixel halo and compute the horizontal separable convolution for all five statistics. The source loops over channels; it does not materialize each statistic as a full global-memory image between passes.
- Lines 209–260 apply the vertical pass, compute local SSIM, and write the SSIM map. Lines 262–275 optionally save partial derivatives for training.
- Lines 246–257 clamp each variance to at least zero and clamp the output SSIM value to `[-1,1]`. The original PyTorch implementation does neither explicit clamp. These safeguards create small FP32 differences for cancellation-sensitive inputs; they are part of upstream behavior and were not altered.
- `fusedssim_backwardCUDA` starts at line 288. It stages the three derivative contributions in shared memory (`sData`, `sScratch`, lines 310–313), applies the separable Gaussian adjoint, and combines the local chain-rule terms into the gradient for `img1`. The PyTorch wrapper's `backward()` is at `__init__.py:41–57`.
- The C++ wrapper launches one forward CUDA kernel (`ssim.cu:437–474`) and one backward CUDA kernel (`ssim.cu:483–516`). Scalar map averaging is performed by the PyTorch wrapper.

Thus, the tested optimization fuses tile loading, the two separable convolution passes, local moment/SSIM evaluation, and derivative preparation. Shared-memory reuse avoids writing each convolutional statistic to global memory and rereading it in later convolution launches. Upstream also exploits Gaussian symmetry and reuses each loaded sample across several statistics. These claims are directly visible in the implementation above; no claim about an unobserved cache counter or measured occupancy is made.

## Mathematical and numerical equivalence

Both implementations use the same SSIM formula, 11-tap Gaussian neighborhood, zero-padded `same` map, C1/C2, and full-map mean. Where the variance and map clamps are inactive, the local-moment expressions and their derivatives agree. In finite precision the fused implementation changes the evaluation order and applies the clamps described above. It zeroes the stored derivatives when a map value is clipped, while the variance clamp has no separate derivative mask. The checks below quantify numerical differences for the tested inputs.

Measured FP32 checks are in `results/ssim_correctness.csv` and `results/ssim_gradient_validation.csv`. Real Playroom render/GT SSIM differed by `4.64e-5` absolute; DrJohnson differed by `2.03e-6`. Their gradient relative-L2 errors were `6.06e-4` and `2.34e-4`, with cosine similarity above `0.9999998`. All tested outputs and gradients were finite. On an identical-image input, the absolute gradient discrepancy was only `1.82e-9`; the large relative-L2 value is ill-conditioned because the reference gradient norm is only `7.19e-9` (`results/ssim_numerical_audit.csv`). On a constant image pair, the FP32 scalar discrepancy was `2.26e-4`: the Fused value was closer to a same-window FP64 reference (error `3.40e-5`) than the original FP32 result (error `2.60e-4`). This is the observed effect of cancellation and the explicit variance clamp, not an arbitrary tolerance adjustment.

These values describe the archived inputs. The current fresh-output validation command uses different synthetic sizes and an epsilon-`1e-3` finite-difference check. The report's refined check used epsilon `0.01`. See the [fixture and result-file mapping](README.md#fresh-validation-and-the-reports-archived-results) for the exact dimensions, recorded seeds and CSV sources.

## Build and compatibility

Upstream README lists tests on newer combinations (Torch 2.3.1/cu118, 2.4.1/cu124, 2.5.1/cu124). This checkout compiled and imported in the existing ARC environment (Torch 2.1.1, runtime/toolkit CUDA 12.1, GCC 9.4, RTX 3080 Ti CC 8.6) without upgrading it. The upstream setup uses `CUDA_ARCHITECTURES=86`; the build also had `TORCH_CUDA_ARCH_LIST=8.6`, and used the environment toolkit via `CUDA_HOME=/root/autodl-tmp/arc_repro`. No compatibility patch was needed in upstream CUDA source.

Recorded environment and source versions are in [`environment_info.txt`](environment_info.txt) and [`commits.txt`](commits.txt); the integration diff is [`patches/train_fused_ssim.diff`](patches/train_fused_ssim.diff). The historical `logs/install_fused_ssim.log` is not included in this repository. Current installation commands are in the [root README](../../README.md#install).
