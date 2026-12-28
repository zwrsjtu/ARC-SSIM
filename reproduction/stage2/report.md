# ARC-SW 第二阶段复现报告

日期：2026-12-17。平台为本机 NVIDIA RTX 3080 Ti。本文区分源码事实、原作者结果、本阶段实测和基于结果的解释。本阶段只复现 ARC-SW 已有实现，没有提出新算法、实现 ARC-HW 或修改 CUDA 归约算法。第一阶段文件与模型在当时的实验中未覆盖；当前仓库保留本阶段的源码和紧凑 CSV 结果。

本文是历史实验记录。下文的机器绝对路径、模型、`figures/`、`logs/` 和 `results/*_raw/` attempt 目录沿用原实验布局；这些产物目录未随当前 Stage 2 仓库提交。现存数据见 [`results/`](results/)，最终课程报告的图表与计算口径见[论文数据索引](../REPORT_DATA_INDEX.md)。当前环境安装和新运行入口见[仓库 README](../../README.md)。

## 1. 研究问题和源码语义

3D Gaussian Splatting 反向传播将不同像素的梯度累加到共同 Gaussian 参数。原始 CUDA 路径对每个贡献直接执行全局 `atomicAdd`。ARC 的核心思路是在 warp 内合并相同地址的梯度，再按 warp 内活跃贡献数选择在 SM 归约或直接走全局 atomic。ARC-SW 提供 Butterfly（SW-B）和 Serialized（SW-S）两种软件实现。[ARC ASPLOS 2025 论文](https://people.mpi-sws.org/~cgiannoula/assets/publications/ARC_asplos25_full.pdf)；[作者 DISTWAR 仓库](https://github.com/Accelsnow/gaussian-splatting-distwar)。

用户给出的 arXiv:2401.05345 是较早的 DISTWAR 预印本，不是 ARC 论文编号；本项目复现的是 ARC 论文的软件路径所对应的 Accelsnow DISTWAR 仓库。源码路径、函数、关键行号、伪代码及归约流程图见 [source_analysis.md](source_analysis.md) 和 归约流程图（原文件 `figures/reduction_flow.pdf`）。

在固定 Rasterizer commit `04ceb4d99cb5914cd0a3939793fe5693e961c6dd` 中：

- `BACKWARD::render`（`backward.cu:1081–1119`）在进程首次 backward 时读取并缓存 `BW_IMPLEMENTATION` 和 `BALANCE_THRESHOLD`。源码阈值默认是 0，README 写 8；所有本次实验都显式设为阈值。Baseline 为 mode 0，不使用阈值。比较符是 `>=`；源码只显式断言阈值不大于 32，实验使用的合法域为 0–32。负值会转成 unsigned 大数，不属于支持用法。
- `atomred_vec`（`backward.cu:401–446`）用于 SW-S。`__match_any_sync(__activemask(), idx)` 得到当前执行路径中目标相同的 lane mask，`popc(mask)` 是活跃同地址 lane 数。达到阈值后，最低 lane 作为 leader，按 peer 顺序串行 shuffle 并累加 9 个分量，再发 9 个 atomic；否则每个有效 lane 直接发 atomic。阈值 0 时，即使只有一个匹配 lane 也进入 helper/reduction 分支；阈值 32 时，必须 32 个匹配 lane 都参与才归约。
- Butterfly 路径（`renderCUDABW_butterfly`，`backward.cu:723–849`）把不参与的 lane 标为 `skip`，用 ballot 计数有效贡献。归约要求 `__match_any_sync` 返回完整 32-lane mask，并且有效贡献数 `>= threshold`；每个分量按 16、8、4、2、1 做五轮 butterfly shuffle，仅 lane 0 发 9 个 atomic。不满足条件就回退到有效 lane 各自执行原子更新。阈值 32 要求全 warp 都有有效贡献。
- SW-B 具有源码上的 full-warp 同地址检查；但该 kernel 对同一 `j` 使用共同的 `collected_id[j]`，在当前控制流中该地址匹配条件通常天然成立。因此本次观察到的 SW-B 阈值曲线主要随有效贡献数变化，不能把它解释成地址不匹配的实测比例。
- SW-B 的归约深度固定为五轮；SW-S 的 leader peer 循环随匹配 lane 数串行增长。该实现差异与 SW-B 更快的实测一致，但本次没有硬件计数器来量化 shuffle、原子事务或 warp stall。

## 2. 环境、数据和公平性

环境、commit、数据下载校验及安装记录沿用第一阶段：RTX 3080 Ti 12 GiB、CC 8.6，Python 3.11.6、PyTorch 2.1.1+cu121、CUDA Toolkit 12.1、GCC/G++ 9.4。使用既有 Conda 环境 `/root/autodl-tmp/arc_repro` 和数据盘上的既有数据，不重复下载或重配环境。阶段一环境记录见 [environment_info.txt](../stage1/environment_info.txt)，代码版本见 [commits.txt](../stage1/commits.txt)。

Playroom 使用 1264×832 原始分辨率，DrJohnson 使用 1332×876 原始分辨率。训练均为 7000 steps、seed 0、官方 `--eval` 划分、`--data_device cpu`、原优化器、densification 和 SH 设置。每种实现同一 CUDA 扩展；训练 stdout 的模式/阈值标记均已核对。实验串行使用单张 GPU。`nvidia-smi` 运行前快照和逐秒采样均保留；没有观察到其他计算进程。显存、温度、功耗、时钟和利用率为采样指标，短于采样周期的峰值可能漏掉。

重复实验的端到端时间用外部 wall-clock；训练循环时间取 tqdm 的 7000-step 汇总；CUDA Event iteration 区间是原训练代码记录的前向至 backward 区间，终止于 optimizer/densification 之前。三次实验的 between-run SD 是各次 run 的均值间样本标准差；raw CSV 中的 iteration SD 是单次运行内的变化；test-view SD 是同一次模型在不同测试视角间的差异。三者分开保留。

## 3. Playroom 三次正式训练

第一阶段的每种方法一次运行，在命令、7000 iterations、seed、阈值、分辨率、评估设置、stdout 模式标记和计时口径核对一致后，作为 run 1；新增 r2/r3 均从头初始化，均为 7000 steps。Speedup 使用各方法平均时间之比：`mean(Baseline time) / mean(method time)`，不是先算每次 speedup 再求均值。

| Method | E2E time (s) | Loop time (s) | CUDA Event interval (ms) | Loop it/s | Sampled peak VRAM (MiB) | GPU util. (%) | PSNR | SSIM | LPIPS | Gaussian count | Final loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 280.674 ± 1.082 | 244.333 ± 1.528 | 28.826 ± 0.229 | 28.650 ± 0.179 | 3830 ± 281 | 77.761 ± 0.448 | 29.491 ± 0.060 | 0.897624 ± 0.000560 | 0.287752 ± 0.000531 | 1,576,673 ± 2,500 | 0.025655 ± 0.000095 |
| SW-B | 197.973 ± 1.046 | 161.667 ± 1.155 | 16.995 ± 0.153 | 43.300 ± 0.308 | 3844 ± 260 | 72.202 ± 0.612 | 29.457 ± 0.055 | 0.897326 ± 0.000516 | 0.286994 ± 0.001065 | 1,576,447 ± 3,789 | 0.025897 ± 0.000126 |
| SW-S | 249.636 ± 2.961 | 213.000 ± 3.000 | 24.357 ± 0.462 | 32.868 ± 0.463 | 3653 ± 185 | 75.475 ± 1.217 | 29.412 ± 0.127 | 0.897150 ± 0.000458 | 0.287150 ± 0.000100 | 1,573,264 ± 6,050 | 0.025637 ± 0.000070 |

表中均为 mean ± sample SD，n=3 个独立训练。比值加速：SW-B 的 E2E/loop/CUDA Event interval 分别为 **1.418× / 1.511× / 1.696×**；SW-S 为 **1.124× / 1.147× / 1.184×**。Quality 表中 SD 是三次模型测试均值之间的 run-to-run SD。单个 run 每视角的质量变化见 `repeated_runs.csv` 的 `*_test_view_sd` 字段。

每个最终 checkpoint 的另一个独立固定视角 profile（5 个相同测试视角、每视角 20 warm-up + 50 Event 样本，kernel 另用 profiler 采集）得到：

| Method | Full backward Event (ms) | Backward Rasterizer kernel (ms) | Kernel speedup |
|---|---:|---:|---:|
| Baseline | 22.226 ± 0.249 | 16.524 ± 0.277 | 1.000× |
| SW-B | 10.370 ± 0.052 | 4.782 ± 0.014 | 3.455× |
| SW-S | 19.001 ± 0.072 | 13.345 ± 0.070 | 1.238× |

这里 SD 是三个 checkpoint profile 均值之间的样本标准差；view 和单次 backward 样本的 SD 另见 [repeated_kernel_profiles.csv](results/repeated_kernel_profiles.csv)。

## 4. 固定工作负载 Threshold 消融与梯度验证

固定 Playroom Baseline 7000-step PLY（SHA-256 在 raw CSV），Gaussian 数 1,578,542；相机索引 0、7、14、21、28，分辨率和 loss 与训练相同。对每个 mode/threshold 启动独立进程，避免 Rasterizer 缓存环境变量；每个视角 20 次 warm-up、50 次 CUDA Event `loss.backward()` 测量，独立 PyTorch Profiler capture 单个 backward kernel。无 optimizer step、无 densification、无参数更新；每次 backward 重建计算图并清空 `.grad`。Baseline 加 SW-B/SW-S × 9 阈值 × 3 个独立进程共 57 个有效配置、14,250 次正式 backward 样本、285 个 kernel profile 样本。每个方法/阈值完整统计包含均值、中位数、样本 SD、P95、进程均值 SD 和相对 Baseline speedup，见 [threshold_ablation.csv](results/threshold_ablation.csv) 与 [per-view 明细](results/threshold_latency_by_view.csv)。

| 实现 | 最低 kernel latency 阈值 | Kernel latency / speedup | 最低 full-backward latency 阈值 | Full backward / speedup |
|---|---:|---:|---:|---:|
| Baseline | — | 16.347 ms / 1.000× | — | 22.138 ms / 1.000× |
| SW-B | **16** | 4.597 ms / **3.558×** | **12** | 10.200 ms / **2.170×** |
| SW-S | **28** | 10.882 ms / **1.502×** | **32** | 16.722 ms / **1.324×** |

最佳点依赖计时范围。阈值 8 的 full-backward/kernel latency 分别为 SW-B 10.362/4.670 ms（2.136×/3.503×），SW-S 19.075/12.960 ms（1.161×/1.261×）。SW-B kernel 从 threshold 0 的 5.336 ms 降至 16 的 4.597 ms，再升至 threshold 32 的 7.840 ms；过低时归约工作本身带来开销，过高时更多 warp 回退到直接 atomic。SW-S 在扫描点上随 threshold 增大而改善，kernel 在 28 最低、32 稍高，full backward 在扫描端点 32 最低；这只说明本工作负载在 `[0,32]` 的扫描结果，不外推到未测平台或其他 workload。

按 5 个相机视角分别求 full-backward 最优阈值：SW-B 为 `[12,16,12,16,12]`，SW-S 为 `[32,32,28,32,28]`。SW-B 各视角的最优点集中在 12–16；SW-S 为 28–32。源码中的 SW-B full-warp match 判据在当前 `collected_id[j]` 控制流中通常天然成立，因此本次并未观测或推断地址不匹配比例。低阈值使 SW-S 的串行 helper 更常执行；高阈值则让较小匹配组走 atomic 路径。阈值性能是归约开销与全局 atomic 路径之间的测量折衷，未测 atomic 数量或单位争用。

所有优化路径梯度均有限。梯度与 Baseline 相比，所有配置的最大绝对误差不超过约 `1.11e-4`，跨视角平均相对 L2 误差约为 SW-B `7.4e-5–6.1e-4`、SW-S `3.8e-4–9.0e-4`；Baseline 重复参考本身的相对 L2 差异均值约 `4.26e-4`。浮点归约顺序变化允许产生低位差异，不要求 bitwise identity。详细每视角数据见 `gradient_validation.csv`。

图表： threshold latency（原文件 `figures/threshold_backward_latency.pdf`）、threshold speedup（原文件 `figures/threshold_speedup.pdf`）、per-view curves（原文件 `figures/threshold_latency_by_view.pdf`）、gradient error（原文件 `figures/gradient_error.pdf`）。误差字段区分 pooled iteration SD、process-mean SD、view SD；图注注明所用口径。

## 5. DrJohnson 跨场景验证

三种方法各训练一次 7000 steps、seed 0、threshold 8、官方 eval split、`--data_device cpu`，均使用 1332×876 原始分辨率。每个方法官方 metrics.py 评估同样的 33 个测试视角。固定状态 kernel profile 则对同一个 DrJohnson Baseline checkpoint、同一组 5 个相机、每视角 20 warm-up + 50 Event backward 样本重复三个独立进程；Kernel 另行 profiler capture。这将不同训练轨迹与 kernel 工作负载对照分开。

| Method | E2E training (s) | Loop (s) | E2E speedup | Rasterizer kernel (ms) | Kernel speedup | Full backward (ms) | Sampled peak VRAM (MiB) | Gaussian count | Loss | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 323.013 | 281 | 1.000× | 21.799 | 1.000× | 27.361 | 5179 | 1,882,319 | 0.030282 | 27.0363 | 0.861143 | 0.332293 |
| SW-B | 228.114 | 186 | 1.416× | 6.485 | 3.362× | 12.782 | 5179 | 1,883,540 | 0.030578 | 27.0279 | 0.862041 | 0.332217 |
| SW-S | 287.453 | 245 | 1.124× | 17.535 | 1.243× | 23.070 | 4989 | 1,879,109 | 0.030243 | 27.0295 | 0.861449 | 0.332822 |

正式训练 `n=1`，因此不报告 run-to-run SD。固定状态 full-backward 每组 750 个 CUDA Event 样本；kernel 每组 15 个 per-view profiler 结果。质量 CSV 的 `*_test_view_sd` 是 33 个相机之间的 SD，不是重复运行标准差。

Playroom 到 DrJohnson，Gaussian 数从约 1.577M 增至 1.882M，分辨率像素数也略增。Measured E2E speedup 接近（SW-B 1.418× vs 1.416×，SW-S 1.124× vs 1.124×）；固定状态 kernel speedup 在 DrJohnson 稍低（SW-B 3.362× vs Playroom threshold 8 的 3.503×；SW-S 1.243× vs 1.261×）。这是两种场景的实测差异；由于未取得 atomic transaction 或地址争用计数，不能断言差异来自更多或更少的原子冲突。测试集同视角对照见 render comparison（原文件 `figures/render_comparison.pdf`），性能见 cross-scene speedup（原文件 `figures/cross_scene_speedup.pdf`）。

## 6. SW-B 与 SW-S 的性能差异

在 Playroom 固定 threshold 8 的逐 checkpoint profile 中，SW-B Rasterizer kernel 平均 4.782 ms，SW-S 13.345 ms；在相同 Baseline PLY 的阈值消融中分别为 4.670 ms 和 12.960 ms。训练重复实验的 E2E speedup 为 1.418× 对 1.124×。这与实现路径相符：SW-B 五轮树形 shuffle 的深度固定；SW-S leader 需要按同地址 lane 串行获取并累加各 peer 的 9 个分量，增加动态 lane 处理、shuffle 和分支开销。SW-B 还把 skip lane 以零值纳入 butterfly，SW-S 则从活动执行路径匹配 lane。阈值决定 reduction/atomic fallback 的比例。

以上机制解释受到源码支持，不能替代硬件计数器测量。Nsight Compute 访问 GPU performance counters 失败，错误为 `ERR_NVGPUCTRPERM`；没有修改驱动、内核模块或权限，也没有反复尝试相同失败操作。Nsight Systems 不可用。没有报告 atomic transaction count、SM occupancy、memory throughput 或 warp stall 数值。PyTorch Profiler 只用于单独的目标 backward kernel duration capture。

## 7. Amdahl's Law 与不同计时层级

在三次独立的插桩训练中，以 CUDA Event 覆盖完整 7000 次 `loss.backward()`；每个模式另记录每步原有 forward-to-backward Event interval，以及包括初始化、最终测试评估和模型保存的进程 wall。插桩只创建并记录 Events，不改变 CUDA kernel 或训练数学逻辑，运行后 `train.py` 已恢复干净。Baseline 的 backward Events 占迭代 Event interval **66.73%**、占插桩进程 E2E wall **47.73%**。

按 `S_total = 1 / ((1-f) + f/S_backward)`，用完整训练中的 backward Event speedup 作局部加速：

| Method | Full backward speedup in profile | Amdahl iteration prediction | Profile iteration interval measured | Amdahl E2E prediction | Profile E2E measured | Formal repeated E2E |
|---|---:|---:|---:|---:|---:|---:|
| SW-B | 2.411× | 1.641× | 1.601× | 1.388× | 1.361× | 1.418× |
| SW-S | 1.293× | 1.178× | 1.152× | 1.121× | 1.109× | 1.124× |

插桩 profile 的 iteration prediction 相对误差分别 −2.43% 和 −2.21%。未插桩正式三次运行的 Loop speedup 为 SW-B 1.511×、SW-S 1.147×；其 CUDA Event interval speedup 为 1.696×、1.184×。固定状态 Rasterizer kernel speedup（SW-B 约 3.5×、SW-S 约 1.26×）是更窄的计时范围，不能拿它直接代替完整 backward 加速后推训练总时间。分层对照图见 multi-level speedup（原文件 `figures/multi_level_speedup.pdf`） 和 Amdahl comparison（原文件 `figures/amdahl_speedup.pdf`）。

另对每种模式同一完整训练记录的 early 101–200、middle 3451–3550、late 6901–7000 三个 100-step 窗口做 backward Event 统计。高斯数量在初始化时为 37,005，末期分别约 1.574M、1.580M、1.574M；原训练脚本只在最终 testing iteration 写 `total_points`，所以中间窗口 Gaussian 数量不可测。阶段 latency 可观察，但不能只凭这些数据把变化归因于 Gaussian 数增长，也不能伪造中间数量。窗口内 SD 是同一次插桩训练的 iteration SD，不是 run SD。

## 8. 与论文结果对照

ARC 论文 §7.2 在 RTX 4090 报告 ARC-SW 平均 gradient computation speedup 2.44×（最高 5.7×）、E2E 1.41×（最高 2.4×）；RTX 3060 对应平均 1.74× 与 1.21×。作者在 ARC-SW 实验中对同一配置运行 10 次，并在 RTX 4090 上扫描阈值 0、8、16、24；最优 threshold 随 workload 变化，阈值 0 或 24 可能令工作偏向 SM reduction 或 L2 ROP atomic 一侧。[论文 §6–7](https://people.mpi-sws.org/~cgiannoula/assets/publications/ARC_asplos25_full.pdf)。本次平台为 RTX 3080 Ti，重复数为 3，增加了 12–32 的扫描点，工作负载限定在 Playroom/DrJohnson。SW-B 阈值 16 的 kernel 最优与作者阈值候选之一相同；SW-S 最优位于本次扫描 28–32。即使本次 SW-B Playroom E2E 1.418× 与作者 RTX 4090 跨 workload 平均 1.41× 数值相近，也不是相同平台或统计总体，不能据此声称复现论文平均值。

## 9. 运行成本、故障记录与限制

按所有独立训练/profile worker 的 wall-clock 记录，新增 GPU worker 总计 **5282.067 s（88.03 min）**。其中 Playroom threshold 57 次成功和 2 次失败尝试共 1734.991 s；成功部分 1700.204 s，失败记录保留 34.787 s。错误分别是 benchmark 参数对象初始化错误（在 GPU 测量前失败）和结果 CSV 字段列表遗漏（测量执行后采集器失败）；修复后使用新 attempt 完成，失败数据没有混入汇总。DrJohnson collector 首次假设数据集在仓库内而触发 `StopIteration`；现使用实际数据盘路径重跑 collector，训练/评估均未重复或丢弃。Amdahl post-processor 的首次 CSV assembly `KeyError` 同样已修复；失败调用未写表，之后成功处理既有数据。具体见 `logs/`。

GPU 利用率 1 秒采样共覆盖 5235.4 s；对采样百分比积分约为 2984.4 GPU-busy-equivalent seconds（49.74 min），不含未单独采样的 render/metrics 评估作业。新增 r2/r3 与 DrJohnson render/metrics 的 tqdm 进度时间约 727 s，另加这部分后记录的 worker/progress 时间约 6009 s（100.15 min）；这不是额外精确 GPU busy 时间，render/metrics 包装器没有记录完整 process wall。计算细节当时写入 `logs/actual_resource_usage.txt`，该原始记录未随当前仓库提交。

数据盘为 50 GiB；开始时约有 18 GiB 可用，结束时 43 GiB 已用、8.0 GiB 可用。所有数据、模型和日志均在现有数据盘，没有清理或覆盖既有结果。主要限制：每个场景只用 seed 0；Playroom 有三次训练，DrJohnson 每种方法只有一次；性能计数器受系统权限限制；中间 Gaussian 数未记录；显存和利用率是 1 秒采样；误差条统计口径随图注明确；无 ARC-HW 实验。

## 10. 历史复现命令

以下保留原实验机器的执行命令与目录约定；当前安装和新输出运行方式见[仓库 README](../../README.md)。其中 Amdahl 流程依赖 `patches/train_backward_event_instrumentation.patch`，此补丁未归档，相关命令在当前仓库不能原样重跑；已归档结果仍见 [amdahl_analysis.csv](results/amdahl_analysis.csv)。

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/arc_repro

# 新增 Playroom 两轮独立训练及官方 quality evaluation
bash reproduction/stage2/scripts/run_repeated_training.sh
bash reproduction/stage2/scripts/evaluate_repeated_runs.sh
python reproduction/stage2/scripts/collect_repeated_runs.py --root .
bash reproduction/stage2/scripts/run_repeated_kernel_profiles.sh

# 固定 PLY、五个视角、20 warm-up / 50 measurement、9 阈值及梯度验证
bash reproduction/stage2/scripts/run_threshold_sweep.sh

# DrJohnson 三种 7000-step 训练、render/metrics 和共同模型 profile
bash reproduction/stage2/scripts/run_drjohnson.sh
bash reproduction/stage2/scripts/evaluate_drjohnson.sh
bash reproduction/stage2/scripts/run_cross_scene_fixed_benchmark.sh
python reproduction/stage2/scripts/collect_drjohnson.py --repo-root .

# 历史 Amdahl 命令：所需插桩补丁未包含在当前仓库
bash reproduction/stage2/scripts/run_amdahl_profiles.sh
python reproduction/stage2/scripts/analyze_amdahl.py --repo-root .
python reproduction/stage2/scripts/plot_stage2_final.py --stage-root reproduction/stage2
```

## 11. 结果索引

- 重复运行原始值与统计：`results/repeated_runs.csv`、`results/repeated_runs_summary.csv`。
- 每 checkpoint kernel profile：`results/repeated_kernel_profiles.csv` 和 raw profile/latency CSV。
- Threshold 与梯度：`results/threshold_ablation.csv`、`results/threshold_latency_by_view.csv`、`results/gradient_validation_summary.csv`。
- DrJohnson：`results/cross_scene_benchmark.csv`、`results/cross_scene_fixed_workload.csv`、`results/cross_scene_quality.csv`。
- Amdahl 与 phase：`results/amdahl_analysis.csv`、`results/training_stage_profile.csv`。
- 原 PNG/PDF 图表写入 `figures/`；原运行命令、GPU 状态、采样和 stdout 写入 `logs/` 与 `results/*_raw/` attempt 目录。当前 GitHub 未包含这些目录，保留的是上述紧凑 CSV 和脚本源码。
