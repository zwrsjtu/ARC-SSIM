# 最终补充实验报告：Playroom 30k 长程训练

## 1. 目的与范围

Stage 1–3 已完成 ARC 复现与 Torch/Fused SSIM 的 2×2 消融。本补充实验只验证三个已有条件在原始 3DGS 30k 训练周期中的表现：Baseline + Torch SSIM、ARC-SW-B + Torch SSIM、ARC-SW-B + Fused SSIM。没有引入 Fused Adam、ARC-Hybrid 或其他算法，也没有改动 ARC Rasterizer 与 Fused SSIM 的算法。

这里的 30k 结果全部来自本批同环境训练；Stage 2/3 的 7k 时间不参与本报告的 speedup 计算。三组均为 seed 0 的一次独立运行，因此不报告运行间标准差，也不据此声称统计等价。

## 2. 环境和控制变量

- GPU：NVIDIA GeForce RTX 3080 Ti，12 GiB，Compute Capability 8.6；Driver 580.76.05。
- Python 3.11.6、PyTorch 2.1.1、CUDA runtime 12.1、Conda 内 CUDA Toolkit/nvcc 12.1.105、GCC/G++ 9.4.0。
- 场景：Deep Blending Playroom，1264×832，官方训练/测试划分。
- 三组均从头训练 30,000 iterations，seed 0，`BALANCE_THRESHOLD=8`，`--eval --data_device cpu`。
- 保留原始训练策略：SH degree 3，每 1,000 步提升一次；position LR 从 0.00016 衰减至 0.0000016，delay multiplier 0.01、max steps 30,000；densification 从 500 步后开始、每 100 步执行、15,000 步停止，梯度阈值 0.0002、`percent_dense=0.01`；opacity reset interval 3,000；Adam 原配置及 `eps=1e-15`。
- 三组顺序执行。训练内评估和 PLY 保存均在 7k、15k、30k；训练命令和每组 GPU 前后状态保存在 `commands.md` 与 `logs/`。

逐步确认的 schedule 和确切运行命令见 [`commands.md`](commands.md)，机器环境见 [`environment_info.txt`](environment_info.txt)。本次仅对 `train.py` 增加可关闭的 5k 区间计时写出，补丁在 `patches/stage_timing_instrumentation.patch`；事件区间结束点仍位于 optimizer step 之前。

## 3. 30k 主结果

每格为一次 seed 0 实测，不含 SD。最终质量由官方 `render.py` 和 `metrics.py` 在 29 个测试相机上计算。显存为训练期间 1 秒间隔 nvidia-smi 采样峰值。

| Method | E2E time (s) | Training loop (s) | CUDA Event render/loss/backward (ms) | Loop ms/iter | Loop iter/s | Sampled peak VRAM (MiB) | Final Gaussians | Final loss | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline + Torch | 1481.458 | 1473.513 | 34.933 | 49.117 | 20.360 | 5275 | 2,327,944 | 0.0137116 | 29.9371 | 0.907753 | 0.243507 |
| ARC-SW-B + Torch | 1158.330 | 1150.145 | 24.032 | 38.338 | 26.084 | 5383 | 2,328,893 | 0.0137862 | 29.9604 | 0.906804 | 0.243699 |
| ARC-SW-B + Fused SSIM | 975.539 | 967.444 | 18.167 | 32.248 | 31.010 | 5095 | 2,308,314 | 0.0137947 | 30.1076 | 0.907371 | 0.243749 |

**加速计算使用 E2E wall time：**

- ARC-SW-B 对 Baseline：1481.458 / 1158.330 = **1.279×**，耗时下降 21.81%。
- ARC-SW-B + Fused SSIM 对 Baseline：1481.458 / 975.539 = **1.519×**，耗时下降 34.15%。
- 组合对 ARC-SW-B：1158.330 / 975.539 = **1.187×**，在 ARC 基础上再减少 **15.78%** E2E 时间。

训练 loop 和 E2E 的绝对差分别约 7.95、8.18、8.10 秒，主要覆盖训练进程启动和外围开销。Loop wall 包含训练内评估、保存、densification 和 optimizer；CUDA Event 区间仅从迭代开始到 backward 完成，不含 optimizer、densification、训练内评估与保存。因而 Event speedup（Baseline/ARC/组合为 1.000×/1.454×/1.923×）不能代替 E2E speedup。

## 4. 训练阶段与规模变化

每 5k 步区间 wall time、CUDA Event 均值/样本 SD、区间末 Gaussian 数和 EMA loss 已逐行保存于 [`long_training_intervals.csv`](results/long_training_intervals.csv)。所有 90,000 个单步 CUDA Event 观测在 [`long_training_iteration_timing.csv`](results/long_training_iteration_timing.csv)；TensorBoard scalar 导出在 [`training_scalars.csv`](results/training_scalars.csv)。这里的 SD 是**同一次训练内迭代 Event 耗时的样本 SD**，不是独立运行 SD。

Baseline 的 CUDA Event 均值从 1–5k 的 27.650 ms 升至 10–15k 的 40.552 ms；ARC 从 15.733 ms 升至 27.339 ms；组合从 10.679 ms 升至 20.581 ms。三者在 15k 后的区间值分别约为 33–38、25.8–26.7、19.7–21.0 ms。各组 Gaussian 数随 densification 增至约 2.31–2.33M，15k 之后保持稳定。该数据表明测得的迭代区间耗时随训练阶段与模型规模变化；它本身不能证明冲突数或某个硬件计数器的变化。

## 5. 重建质量和 time-to-quality 观察点

| Method | 7k PSNR / SSIM / LPIPS | 15k PSNR / SSIM / LPIPS | 30k PSNR / SSIM / LPIPS |
|---|---|---|---|
| Baseline + Torch | 29.2743 / 0.897475 / 0.287468 | 30.1174 / 0.909542 / 0.251701 | 29.9371 / 0.907753 / 0.243507 |
| ARC-SW-B + Torch | 29.3314 / 0.896406 / 0.287564 | 30.0154 / 0.907939 / 0.252393 | 29.9604 / 0.906804 / 0.243699 |
| ARC-SW-B + Fused SSIM | 29.5314 / 0.897868 / 0.287858 | 30.2380 / 0.909366 / 0.252583 | 30.1076 / 0.907371 / 0.243749 |

30k 时组合相对 Baseline 的 PSNR 高 0.1705 dB，SSIM 低 0.000382，LPIPS 高 0.000241；指标方向略有不同，绝对差都很小。单次训练不足以证明质量统计等价。Gaussian 数也存在约 0.84% 的组间差异，可能由训练轨迹和浮点累加顺序差异共同造成，不能将它单独归因于 Fused SSIM。

[`time_to_quality.csv`](results/time_to_quality.csv) 保留 7k/15k/30k 三个检查点的质量与 tqdm 最后刷新时间；所有 261 个视角-方法-步数组合的原始指标在 [`long_training_per_view_quality.csv`](results/long_training_per_view_quality.csv)。归档日志中，7k 和 15k 的最后刷新值已经包含该步评估及保存，30k 则在末次评估前关闭进度条。例如基线 7k 先后显示 247、260、277 秒，CSV 保留最后的 277 秒。这些时间的边界不同，不能作为统一的 wall-to-quality。

最终课程报告 §8.2 使用 [`training_scalars.csv`](results/training_scalars.csv) 中每次评估前的 `train_loss_patches/total_loss` 时间戳，减去第 1 步同一标量的时间戳。该口径包含此前的评估，排除启动、首步前段和当前评估；基线 7k 对应 247.09 秒。原始 CSV 保持归档值，图中的质量变化仍以训练步数为横轴，三个检查点不用于推算首次达标时间。

## 6. 渲染图

官方渲染图从 30k checkpoint 的 29 个共同测试视角中，按 Baseline PSNR 升序选取低位、中位和高位视角：`00009.png`、`00007.png`、`00005.png`。每个视角保留 Ground Truth、Baseline、ARC-SW-B 和组合结果的原始 PNG，没有裁剪、重采样或颜色修改。逐文件来源、分辨率、hash 及 per-view 指标在 [`image_manifest.csv`](images/playroom_30k/image_manifest.csv)。

## 7. 资源消耗和后续实验

三次正式训练 E2E wall 合计 3615.327 秒（60.26 分钟）；三组 7k/15k/30k 的独立渲染和官方 metrics 总 wall 为 740.377 秒（12.34 分钟）。本次 P0 训练加评估累计约 **4355.704 秒（72.60 分钟 GPU 作业 wall time）**，不含已做的短 smoke test。nvidia-smi 采样的 GPU 利用率均值为 83.53%–88.26%，采样温度峰值为 68–71°C；采样可能低估瞬时显存峰值。

P0 的三组 Playroom 30k 已完成。DrJohnson 2×2、额外随机 seed、threshold 8/12/16 训练迁移实验未执行。当前无法读取服务器账户的剩余额度或实例计费单价；按要求不推测美元费用，也不在未确认可用预算时继续增加 GPU 工作量。按既有单次 DrJohnson 7k 训练 wall（Baseline 352.6 s、SW-B 256.8 s、组合 209.5 s），并对缺失的 Fused-only 组取已有同场景 7k 时间范围作粗估，DrJohnson 四组训练加一次质量评估约需 **22–26 分钟 GPU wall**；Playroom 新 seed 三组约 **14–15 分钟**；threshold 8/12/16 三组约 **11–13 分钟**。这些是 GPU 时间估算，不是账单价格。固定 checkpoint 历史阈值扫描没有被拼接成新的训练结果。

## 8. 解释边界

本实验只支持这样的结论：在本次 RTX 3080 Ti、seed 0、Playroom 30k 同批环境下，SW-B 比 Baseline 快，且 Fused SSIM 叠加到 SW-B 后进一步缩短端到端 wall time；最终测试集指标没有显示明显的大幅质量下降。单次长训没有运行间 SD，不能确认微小质量差异或 15.78% 增量在不同种子/场景中的统计稳定性。Stage 3 的 7k 结果与本次 30k 数值仅并列作历史背景，未直接混合或作为本次 speedup 的分母。
