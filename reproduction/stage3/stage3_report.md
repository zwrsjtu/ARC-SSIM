# ARC-SW + Fused SSIM：第三阶段实验报告

本文件记录 Stage 3 的归档实验；当前环境配置与运行入口见 [README](README.md)。

## 摘要

本阶段在 ARC-SW 复现代码中接入官方 Fused SSIM，只改变 SSIM 后端，没有采用 Taming 3DGS 的其他优化，也没有改动 ARC CUDA Rasterizer、优化器或密集化策略。平台为 NVIDIA RTX 3080 Ti（12 GiB，CC 8.6），PyTorch 2.1.1 / CUDA 12.1。固定 Playroom checkpoint 的测量显示，原始 SSIM forward 与 backward 共占一个无评估、无密集化的训练式迭代区间约 23.3%。在 1264×832 图像上，Fused SSIM 的局部 forward、backward、总耗时加速比分别为 15.14×、7.62×、10.90×。

Playroom 2×2 实验完成四组各三次 7,000-step 训练。组合组相对 Baseline 的 E2E 加速为 1.725×；相对 ARC-SW-B 单独组再快 1.238×，耗时减少 19.25%。小样本均值显示组合节省时间略小于简单相加模型，尚不足以支持稳定的协同或干扰结论。Playroom 三项重建质量指标没有显示大幅系统性退化。DrJohnson 的三种指定设置各运行一次；E2E 趋势一致，但单次结果不提供运行间方差。

## 1. 研究动机与方法边界

ARC 处理 3DGS 反向传播中多个像素线程向相同 Gaussian 梯度地址写入时的全局原子操作竞争。Fused SSIM 处理训练损失中的 SSIM 局部卷积与统计量计算。二者作用于不同阶段，因此有潜在互补性，但互补收益必须由组合实验测量。

Taming 3DGS §4.2 描述了利用 Gaussian kernel 可分离性进行两次一维卷积，并融合 SSIM 评估的做法。此处只使用对应的官方 Fused SSIM 算子，不使用 Taming 3DGS 的密集化、参数更新、Rasterizer 或其他训练策略。论文和实现来源见文末。

## 2. 代码与数值语义

原始 3DGS 的 `utils/loss_utils.py` 使用归一化 11×11 Gaussian window（σ=1.5）、`padding=5` 的零填充、C1=0.01²、C2=0.03²，再对 RGB 与空间维度的 SSIM map 求均值。训练目标仍为：

```text
L = (1 - lambda_dssim) * mean(abs(render - target))
  + lambda_dssim * (1 - mean(SSIM_map))
```

`train.py::calculate_ssim()` 新增 `--ssim_backend {torch,fused}`。CHW 渲染张量用 `unsqueeze(0)` 作为 NCHW 输入视图传入 `fused_ssim(..., padding="same")`；未额外改变 dtype、输入范围、目标梯度或 reduction。λ_dssim、L1、优化器和 Rasterizer 均未改变。Fused SSIM 扩展是官方 checkout，无上游 CUDA 算法补丁。代码差异保存在 `patches/train_fused_ssim.diff`。

官方 `ssim.cu::fusedssimCUDA` 在 16×16 tile 上加载含 halo 的共享内存 tile，并用水平/竖直 separable pass 计算 x、x²、y、y²、xy 的局部量；中间统计量不逐个写成全图再读回。反向 kernel 使用共享内存和 Gaussian 卷积的可分离伴随操作形成输入梯度。源码实际还会将方差钳制为非负、将 SSIM map 限制在 [-1,1]；原始 PyTorch 版本没有相同的显式 clamp。因此实数定义相同，但有限精度下不能期望逐位相等。详见 `fused_ssim_source_analysis.md`。

## 3. 环境、编译和测试配置

环境沿用 `/root/autodl-tmp/arc_repro`：Python 3.11.6、PyTorch 2.1.1、CUDA runtime/toolkit 12.1、GCC/G++ 9.4.0。编译时使用该环境的 nvcc 12.1.105、`CUDA_HOME=/root/autodl-tmp/arc_repro`、`TORCH_CUDA_ARCH_LIST=8.6`。系统 nvcc 11.8 未用于构建。Fused SSIM commit 为 `a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38`，ARC 基线 commit 为 `1134887b6d0b25636a16a428efb16272fc9e8536`。环境和安装日志见 `environment_info.txt`、`commits.txt`、`logs/install_fused_ssim.log`。

Playroom factorial 使用 1264×832、7,000 iterations、seed=0、BALANCE_THRESHOLD=8、`--eval --data_device cpu`，每组独立初始化三次，组间串行运行。四组为 A `(ARC=0, torch)`、B `(ARC=1, torch)`、C `(ARC=0, fused)`、D `(ARC=1, fused)`。每组先做了 100-step smoke；第一轮 smoke 的计时读取曾在 CUDA Event 尚未可读时访问，失败日志保留。测量点移动到训练已有的 `loss.item()` 同步之后后，四组 retry smoke 全部完成，loss 有限且无 NaN/Inf、illegal access 或 OOM。此改动仅是计时读取位置。

## 4. SSIM 瓶颈和算子微基准

### 4.1 固定 Playroom 训练式区间

使用 SW-B 的 7,000-step checkpoint、五个固定测试视角、每视角 20 次 warm-up 与 50 次 CUDA Event 测量。模型状态不更新。下面 SD 是五个相机均值之间的 SD，不是独立进程 SD。

| 项目 | Mean ± SD (ms) | 计时范围 |
|---|---:|---|
| Forward rasterization | 5.076 ± 0.722 | render forward |
| L1 forward | 0.134 ± 0.0004 | L1 loss |
| Original SSIM forward | 3.761 ± 0.096 | SSIM only |
| Original SSIM backward | 2.993 ± 0.038 | 只计 backward，计算图在计时前建立 |
| Rasterizer backward Event | 8.295 ± 1.099 | 对 render graph 反传全 1 图像梯度 |
| SW-B target kernel | 5.424 ± 0.354 | 单独 PyTorch Profiler capture 的 kernel self CUDA time |
| Adam step | 8.598 ± 0.014 | optimizer step |
| 完整训练式区间 | 28.982 ± 1.836 | render + L1/SSIM + full backward + Adam；不含 densification/eval/save |

SSIM forward + backward 为 6.754 ms，占该区间 **23.30%**。这来自分开的固定状态组件测量，不是对逐 iteration 分解的直接追踪。8.295 ms 的 renderer backward Event 与 5.424 ms 的单 kernel profiler self time 范围不同，不能互换。早期 profiler capture 为 5.335 ± 0.403 ms；汇总采用后来审计文件 `ssim_bottleneck_audited_profiler.csv` 中的 5.424 ± 0.354 ms。早期 SSIM backward 测量误把 forward 算入，36.7% 占比已撤回，原始文件保留供审计。

为统一四个 factorial 条件，又在同一 SW-B checkpoint 上执行一组独立的五视角组件测量（每视角 warm-up 20 次、测量 50 次）。SD 是五个相机均值之间的 SD。这里的 `full loss backward` 在图已建立后计时，包含 SSIM/L1 loss backward 与完整 Rasterizer backward；Profiler kernel 是另一项独立 capture。`full interval` 含 render、loss、完整 backward 和 Adam，并在每次测量后恢复参数。

| 固定状态条件 | SSIM forward (ms) | SSIM backward (ms) | Full loss backward (ms) | Rasterizer target kernel profiler (ms) | Adam (ms) | Full interval (ms) |
|---|---:|---:|---:|---:|---:|---:|
| A Baseline + Torch | 3.851 ± 0.165 | 2.973 ± 0.049 | 23.731 ± 1.302 | 17.726 ± 0.755 | 8.593 ± 0.012 | 41.377 ± 2.154 |
| B SW-B + Torch | 4.048 ± 0.482 | 3.081 ± 0.103 | 11.854 ± 1.025 | 5.626 ± 0.445 | 8.595 ± 0.009 | 29.291 ± 1.966 |
| C Baseline + Fused | 0.328 ± 0.012 | 0.335 ± 0.010 | 21.408 ± 1.275 | 18.017 ± 0.770 | 8.609 ± 0.008 | 35.741 ± 2.004 |
| D SW-B + Fused | 0.338 ± 0.026 | 0.343 ± 0.017 | 9.089 ± 0.986 | 5.974 ± 0.301 | 8.602 ± 0.008 | 23.214 ± 2.013 |

在这批真实渲染张量上，C 相对 A 的前向/反向加速比（`T_A/T_C`）为 11.74×/8.88×，D 相对 B（`T_B/T_D`）为 11.99×/8.99×；它们与连续内存随机输入微基准的 15.14×/7.62×有差异，故两种输入工作负载分别报告。完整固定区间中，D 相对 B 的加速比 `T_B/T_D` 为 1.262×。上表不是训练期间的逐 iteration 组件平均，也不是 n=3 的运行间 SD。

### 4.2 SSIM CUDA Event 微基准

三独立进程；每进程每分辨率/后端/指标 warm-up 30 次、正式采样 100 次。表中 SD 是独立进程均值之间的 SD；P95 为进程内样本 P95 的均值。forward/backward 分别计时，total 是 forward+backward 的完整 SSIM 路径。

| Resolution | Forward Torch → Fused (ms) | Fwd speedup | Backward Torch → Fused (ms) | Bwd speedup | Total Torch → Fused (ms) | Total speedup |
|---|---:|---:|---:|---:|---:|---:|
| 640×480 | 1.059 → 0.137 | 7.75× | 0.888 → 0.315 | 2.82× | 1.966 → 0.473 | 4.16× |
| 1264×832 | 3.536 → 0.234 | **15.14×** | 3.014 → 0.396 | **7.62×** | 6.711 → 0.616 | **10.90×** |
| 1332×876 | 4.051 → 0.268 | 15.13× | 3.424 → 0.387 | 8.85× | 7.491 → 0.675 | 11.09× |
| 1920×1080 | 7.254 → 0.503 | 14.42× | 5.981 → 0.553 | 10.81× | 13.314 → 1.097 | 12.14× |

1264×832 时 CUDA profiler 统计到 forward 设备事件数 28→7，forward+backward 为 61→11（代表性 process）。采样的 PyTorch allocated memory 均值为 228.7 MiB → 84.2 MiB。分辨率越大总体收益较明显，但这是独立 SSIM operator workload，不是每次完整训练迭代的加速比。

## 5. 正确性检查

测试涵盖随机非对齐尺寸、相同图像、全零、常数、高对比棋盘格、边界脉冲，以及已保存的 Playroom/DrJohnson 渲染与 GT。所有输出和梯度均有限。随机和边界输入的 forward 误差约在 1e-8 到 1e-7；完全相同输入为 1。常数图像 forward 绝对差为 2.262e-4，真实 Playroom 渲染/GT 为 4.643e-5，DrJohnson 为 2.027e-6。前两项超过题设给出的初始 1e-5 参考值，因此这里不声称所有输入都满足该数值阈值。

该差异追溯到 upstream fused kernel 的方差与 SSIM map clamp，以及 FP32 消减误差。对常数输入，以相同 11×11 零填充窗口计算的 FP64 参考值为 0.84936897；Original Torch FP32 偏差 2.60e-4，Fused 偏差 3.40e-5。源代码语义差异没有被隐藏或通过放宽阈值处理。

真实 Playroom 输入的 SSIM 梯度 relative-L2 error 为 6.06e-4、max absolute error 2.54e-8、cosine 0.99999986；DrJohnson 分别为 2.34e-4、3.44e-8、约 1.0。完整 Loss 图像梯度 relative-L2 为 5.05e-4 和 1.96e-4。常数输入梯度 relative-L2 为 4.73e-4。相同图像梯度极接近零（Torch norm 7.19e-9），其 relative error/cosine 条件差，最大绝对差仅 1.82e-9，不能据该相对值判断不等价。epsilon=0.01 的有限差分检查在内部和边界像素的误差约 3e-6 或更低。

## 6. Playroom 2×2 正式训练

表内均为三次独立训练的 Mean ± Sample SD；质量先对相同 29 个测试视角求均值，再报告三次训练之间的 SD。峰值显存来自 1 秒 nvidia-smi 采样，可能漏掉瞬时峰值。

| Group | E2E time (s) | Training loop (s) | CUDA Event iteration (ms) | Peak VRAM sampled (MiB) | Gaussian count | Final loss | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A Baseline | 308.767 ± 6.458 | 300.554 ± 6.476 | 32.256 ± 0.873 | 3755.0 ± 333.4 | 1,575,779 ± 1,832 | 0.025513 ± 0.000293 | 29.4882 ± 0.0343 | 0.897028 ± 0.000597 | 0.286903 ± 0.000445 |
| B ARC-SW-B | 221.675 ± 1.396 | 213.548 ± 1.089 | 19.961 ± 0.130 | 3784.3 ± 50.8 | 1,575,825 ± 3,460 | 0.025594 ± 0.000308 | 29.4643 ± 0.1416 | 0.897480 ± 0.000345 | 0.286763 ± 0.000089 |
| C Fused SSIM | 255.565 ± 2.522 | 247.337 ± 2.564 | 24.918 ± 0.286 | 3795.0 ± 171.7 | 1,576,062 ± 5,335 | 0.025840 ± 0.000195 | 29.3989 ± 0.1284 | 0.897197 ± 0.000413 | 0.287700 ± 0.000566 |
| D ARC-SW-B + Fused SSIM | 179.000 ± 1.065 | 170.668 ± 1.136 | 13.805 ± 0.130 | 3811.7 ± 144.9 | 1,574,910 ± 5,478 | 0.025955 ± 0.000178 | 29.4566 ± 0.0583 | 0.897789 ± 0.000399 | 0.287043 ± 0.000639 |

E2E speedups are ratios of the group mean E2E times: ARC alone 1.393×, Fused SSIM alone 1.208×, combined 1.725×. Combined vs ARC-SW-B is **1.238×** and reduces B's mean E2E time by **19.25%**. CUDA Event speedup A/D is 2.336× and loop speedup is 1.761×. These scopes differ: the per-iteration Event ends after backward and excludes optimizer/densification, loop wall includes periodic evaluation/save, and E2E wall includes initialization and all training-run work.

The measured E2E time-savings model gives `T_D_expected = T_B + T_C - T_A = 168.472 s`; observed D is 179.000 s, interaction estimate `T_D - T_D_expected = +10.528 s` (less saving than additive). Independent-mean SE is about 4.129 s and only three runs/group are available. This is a small-sample interaction estimate, not decisive evidence of a reproducible conflict. Multiplying single-factor speedups would not be an appropriate interaction model.

No large quality degradation is apparent in these run means. The group means vary slightly (e.g. PSNR spans about 0.09 dB), Gaussian counts remain near 1.575M, and loss stays finite. With only three runs, this supports “no observed major regression,” not formal statistical equivalence.

## 7. DrJohnson cross-scene experiment

Each method was trained once at the dataset's native 1332×876 resolution for 7,000 steps, seed 0, threshold 8, `--eval --data_device cpu`. Rendering and `metrics.py` use the same 33 test views. Backward kernel timing uses one saved SW-B DrJohnson checkpoint for both ARC modes, five fixed views, 20 warm-ups/50 CUDA Event samples per view; the target kernel is one separate profiler capture per view. Thus the kernel comparison controls Gaussian state, while the training/quality numbers describe each method's own final model.

| Method | E2E (s) | Loop (s) | Event iteration (ms) | Fixed backward kernel (ms) | E2E speedup | Kernel speedup | Peak sampled VRAM (MiB) | Gaussians | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 352.620 | 342.947 | 37.415 | 22.307 ± 4.871 | 1.000× | 1.000× | 4,849 | 1,885,510 | 26.9550 | 0.861412 | 0.333454 |
| ARC-SW-B | 256.772 | 247.097 | 23.583 | 7.772 ± 1.867 | 1.373× | 2.870× | 4,855 | 1,887,802 | 26.9945 | 0.861345 | 0.332890 |
| ARC-SW-B + Fused SSIM | 209.544 | 200.041 | 16.942 | 7.772 ± 1.867 | 1.683× | 2.870× | 5,351 | 1,884,870 | 27.0644 | 0.862466 | 0.331982 |

DrJohnson combined training has a 1.225× speedup over SW-B alone (`T_SW-B/T_combined`), equivalent to an 18.4% reduction in time. The same direction appears in Playroom; numeric speedups differ. DrJohnson's measured fixed backward kernel is slower and its image is larger, but this evidence alone does not identify atomic collision rates or prove the cause. Scene workload, view coverage, and the training trajectory differ; no hardware atomic counters were available. DrJohnson is n=1/method, so quality and speed results have no between-run SD.

## 8. Amdahl analysis and interpretation

The unified same-checkpoint factorial component run estimates `f_arc=0.428` and `f_ssim=0.165`, with local ratios `S_arc=3.151` (17.726/5.626 ms kernel profiler means) and `S_ssim=10.299` (6.824/0.663 ms Torch/Fused SSIM Event). Under unchanged other work and non-overlapping portions, the two-region Amdahl expression predicts **1.790×** for this fixed-interval model. The measured fixed full-interval ratio A/D is **1.782×**, close to that estimate for the same fixed workload. This comparison does not imply a full-training prediction.

An earlier Amdahl row in `results/amdahl_analysis.csv` uses separate P0 captures and gives 1.820×; it is retained for provenance. The unified, same-checkpoint calculation and scope-separated full-training ratios are in `results/amdahl_analysis_v2.csv` and are the preferred interpretation.

This prediction is not presented as the full-training E2E estimate. Its time fractions come from fixed-checkpoint component measurements, while training changes Gaussian count/camera workload over time. The measured factorial ratios are separately reported as: same-run fixed rasterizer target kernel 3.151×; same-run fixed SSIM operator total 10.299×; full training CUDA Event interval 2.336×; loop wall 1.761×; E2E 1.725×. The standalone synthetic-input microbenchmark separately gives 10.903× SSIM total speedup. The event, loop and E2E intervals include different work and should not be collapsed into a single “kernel speedup.”

The operator-level gain is large, but the Fused-only E2E gain is 1.208× because SSIM is only one component of full training. After ARC makes the rasterizer kernel faster, SSIM occupies a larger share of remaining time and has room to add a useful improvement. Measured combined behavior is consistent with complementarity in practical speed, while the time-interaction estimate remains uncertain at n=3.

## 9. Resource use, logs, and limitations

- Formal Playroom factorial training consumed approximately 48.3 minutes of measured E2E wall time (sum of all 12 runs). The three DrJohnson training runs added approximately 13.6 minutes. These totals exclude the 100-step smoke runs, fixed-state microbenchmarks/profiling, rendering and metric evaluation; those operations and GPU snapshots are logged separately.
- Playroom sampled peak VRAM means were 3.76–3.81 GiB. DrJohnson peaks were 4.85–5.35 GiB. One-second nvidia-smi sampling can under-report instantaneous peaks.
- PyTorch Profiler/CUDA Events were used; Nsight Compute hardware counters were not available in the prior environment. No claims are made about atomic transaction count, occupancy, memory bandwidth, or stall reasons.
- Fused SSIM's clamp causes measurable scalar differences for cancellation-sensitive FP32 inputs. Gradient comparisons on real images are small but not bitwise equal.
- Full backward-rasterizer kernel values are fixed-checkpoint profiler results, not averages over every training iteration. DrJohnson factorial data have one run per method; no standard deviation is claimed.
- A preliminary DrJohnson component-profile launch omitted `--eval` and stopped at the camera-count guard before taking measurements; its failure log is preserved. Retry outputs use `--eval` and are the ones reported. The profiling CSV writer initially used a constant method label for Baseline mode 0; the label only was corrected from the logged `BW_IMPLEMENTATION=0` and `renderCUDABW_original` kernel name. Numeric samples were not changed; the audit is `results/profile_metadata_corrections.md`.
- Existing ARC/Baseline comparisons were rerun under one Stage 3 environment for Playroom factorial analysis; historical Stage 1/2 values are not mixed into these means.

## 10. Historical command record

The block below records the original server environment and wrapper arguments used during Stage 3. The current portable runner accepts `GROUP [RUN_ID] [ITERATIONS]`; use the [current README](README.md) for a new run. The historical four-argument calls below are retained as provenance.

```bash
export PATH=/root/autodl-tmp/arc_repro/bin:$PATH
export CUDA_HOME=/root/autodl-tmp/arc_repro
export TORCH_CUDA_ARCH_LIST=8.6
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Smoke test each factorial combination
reproduction/stage3/scripts/smoke_factorial.sh

# One full run per group (choose fresh run IDs and output directories)
reproduction/stage3/scripts/run_factorial_one.sh A 0 torch 1
reproduction/stage3/scripts/run_factorial_one.sh B 1 torch 1
reproduction/stage3/scripts/run_factorial_one.sh C 0 fused 1
reproduction/stage3/scripts/run_factorial_one.sh D 1 fused 1

# DrJohnson single runs
reproduction/stage3/scripts/run_drjohnson_one.sh baseline 0 torch
reproduction/stage3/scripts/run_drjohnson_one.sh arc 1 torch
reproduction/stage3/scripts/run_drjohnson_one.sh arc_fused 1 fused
reproduction/stage3/scripts/evaluate_drjohnson.sh
```

For source inspection and fixed operator benchmarks, see `scripts/validate_fused_ssim.py`, `scripts/ssim_microbenchmark.py`, and `scripts/ssim_bottleneck.py`. Do not reuse an existing model output path; the training wrappers refuse overwrites.

## References

1. Saswat Subhajyoti Mallick et al., “Taming 3DGS: High-Quality Radiance Fields with Limited Resources,” SIGGRAPH Asia 2024. [Paper](https://arxiv.org/abs/2406.15643), [official code](https://github.com/humansensinglab/taming-3dgs).
2. Rahul Goel et al., Fused SSIM implementation, [official repository](https://github.com/rahul-goel/fused-ssim), checkout `a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38`.
3. ARC authors, “ARC: Warp-level Adaptive Atomic Reduction in GPUs to Accelerate Differentiable Rendering,” ASPLOS 2025, [official repository](https://github.com/Accelsnow/gaussian-splatting-distwar).
