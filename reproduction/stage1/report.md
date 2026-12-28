# ARC-SW（DISTWAR）软件实现独立复现报告

日期：2026-12-17。本文将原作者报告、源码观察和本次独立实测分开说明；没有用论文数值填充本机测量结果。

## 1. 研究背景

Differentiable rendering 的反向传播会把大量像素贡献累加到相同 Gaussian 参数。GPU 上的全局浮点原子更新会形成热点。ARC 在 warp 内先合并目标相同的梯度，减少进入全局原子单元的更新：SW-B 使用 butterfly shuffle 归约，SW-S 由 leader lane 串行收集同地址 lane 的梯度，threshold 决定哪些目标在 warp 内归约。本次复现运行作者提供的 ARC-SW CUDA 软件实现，没有实现 ARC-HW，也没有修改 CUDA 计算算法。

## 2. 官方代码与模式核验

用户提供的 arXiv:2401.05345 标题为 2023 年的 DISTWAR 预印本；ASPLOS 2025 论文为 ARC。ARC 论文将同一个 `Accelsnow/gaussian-splatting-distwar` 仓库列为 ARC-SW 开源实现，因此本次同时把它作为 ARC-SW 代码复现目标和 DISTWAR 仓库记录。参考 [DISTWAR arXiv 预印本](https://arxiv.org/abs/2401.05345) 与 [ARC ASPLOS 2025 论文](https://people.mpi-sws.org/~cgiannoula/assets/publications/ARC_asplos25_full.pdf)。本次固定的主仓库及子模块 commit 见 [commits.txt](commits.txt)。Rasterizer 子模块 commit `04ceb4d99cb5914cd0a3939793fe5693e961c6dd` 是 Accelsnow 的 DISTWAR 修改版，不是普通 3DGS rasterizer。三个模式共用这一编译扩展：`BW_IMPLEMENTATION=0` 为 baseline，`1` 为 SW-B，`2` 为 SW-S。

源码 `cuda_rasterizer/backward.cu` 在进程首次调用 backward 时读取并缓存模式和阈值，所以三个模式分别启动进程。源码实际阈值默认值为 0（README 写 8）；本次始终显式设置 `BALANCE_THRESHOLD=8`，并从三份训练 stdout 核对阈值。有效范围为 0–32；相关判断使用 `>=`。SW-S 检查匹配目标的 lane 数，SW-B 还要求 32 个 lane 都匹配同一 Gaussian。Baseline 不使用阈值。

## 3. 软硬件环境

环境首次检查和环境内验证记录见 [environment_info.txt](environment_info.txt)。服务器为 Ubuntu 20.04.5，双路 Intel Xeon Silver 4214R、48 个逻辑 CPU、440 GiB 内存。实际 GPU 是 NVIDIA GeForce RTX 3080 Ti、12,288 MiB、Compute Capability 8.6；驱动 580.105.08。`nvidia-smi` 的 CUDA 13.0 表示驱动兼容级别，不是本机 Toolkit 版本。宿主系统 nvcc 为 CUDA 11.8.89；独立环境 `/root/autodl-tmp/arc_repro` 使用 Python 3.11.6、PyTorch 2.1.1、Torchvision 0.16.1、Torchaudio 2.1.1、CUDA Runtime/Toolkit 12.1、pip 22.3.1。扩展以 `TORCH_CUDA_ARCH_LIST=8.6` 编译，使用宿主 GCC/G++ 9.4.0。CUDA Tensor 计算、`diff_gaussian_rasterization` 和 `simple_knn._C` 导入均已验证成功。

完整依赖导出、pip freeze、conda explicit spec、编译和验证日志在 `environment_export.yml` 与 `logs/`。ARC 论文 Artifact Appendix 记录的验证配置为 CUDA Toolkit 12.2 / GCC 12.1；本机遵循任务与仓库环境的 CUDA 12.1，使用宿主 GCC/G++ 9.4.0，扩展实际编译、导入并通过训练。这是工具链方面的复现差异。配置过程中，宿主 Conda 4.10.3 的镜像配置返回 HTTP 403；安装脚本通过官方 channel URL 和独立 cache 建立环境，没有改全局 Conda 配置。环境中最初出现 PyTorch 2.1.1 与较新 MKL 的 `iJIT_NotifyEvent` 导入问题，固定 MKL 2023.1.0 和 NumPy 1.26.4 后导入及 CUDA 运算通过。CUDA Toolkit 依赖也固定到 12.1，避免求解器误选 13.x。

## 4. 数据集

使用用户指定的原始 3DGS T&T+DB COLMAP 数据压缩包，来源和下载记录见 [dataset_info.txt](dataset_info.txt)。ZIP 大小为 682,628,995 字节，`unzip -t` 完整，SHA-256 为 `816e62f22a161abbfe841d2a6b10cdf036e297c9fa289b3bfeee9c6ec526d7e1`。Playroom 位于 `/root/autodl-tmp/datasets/tandt_db/db/playroom`，包含 225 张 1264×832 图像和 `sparse/0/{cameras.bin,images.bin,points3D.bin}`。DrJohnson 也已下载检查（263 张图像），但未训练。数据、模型和结果都放在独立 `/root/autodl-tmp` 数据盘。

官方 metrics.py 使用 LPIPS VGG16 权重。本次只为该质量指标下载了 VGG16 ImageNet 和 LPIPS 权重，缓存于 `/root/autodl-tmp/torch_cache`；没有下载 Mip-NeRF 360 数据集或 3DGS 预训练模型。

## 5. 实验设置与公平性

主实验为 Playroom 7000 iterations，每种模式各一次，固定 seed 0、官方 `--eval` train/test split、同一 1264×832 分辨率、SH degree、优化器、学习率、densification、保存/测试迭代数、GPU 和同一编译扩展。每组只改变 `BW_IMPLEMENTATION`；threshold 均为 8。三组顺序执行，没有并发 GPU 训练。

统一设置 `--data_device cpu` 以降低相机图像显存占用，不改变 renderer 或训练数学逻辑，但可能增加数据传输时间；因此本文的端到端结果只适用于三组都采用该设置的比较。没有缩小分辨率、关闭 densification 或限制 Gaussian 数量。Smoke、正式训练和 profiler 使用独立输出目录。

计时口径：`training_time_s` 是外部 wall-clock 端到端时间，含 Python 启动、初始化、训练循环、评估和保存；`training_loop_wall_s` 是 tqdm 汇总的 7000 步循环墙钟时间；`mean_iter_cuda_event_ms` 与 `training_compute_time_s` 来自训练代码记录的 CUDA Event 迭代区间。Backward rasterization kernel 时间来自与主实验分开的 PyTorch profiler，在第 6991–7000 次 backward 采集 10 个 kernel 样本。`iteration_time_ms` 是端到端时间除以迭代数，含初始化、评估与保存摊销。显存峰值和利用率由 `nvidia-smi` 每秒采样，短时峰值可能漏采。训练日志只以秒为粒度记录初始化、评估和保存阶段，因此对这些阶段只做近似拆分：初始化约 5 s、测试评估约 8 s、训练子集评估约 7 s、模型保存约 14 s，其余进程开销约 2–3 s；这些不是独立高精度计时器结果。

| 方法 | 初始化约 (s) | 7000 步循环 (s) | 测试评估约 (s) | 训练子集评估约 (s) | PLY 保存约 (s) | 其他端到端开销约 (s) | 端到端实测 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 5 | 244 | 8 | 7 | 14 | 2.7 | 280.687 |
| SW-B | 5 | 161 | 8 | 7 | 14 | 1.9 | 196.928 |
| SW-S | 5 | 213 | 8 | 7 | 14 | 3.0 | 250.023 |

各阶段的整数秒数由秒级训练日志和 tqdm 进度条估计；“其他”由端到端实测时间减去这些估计项得到。端到端总时间本身来自纳秒时钟测量。

## 6. Smoke test

三个独立 100-step smoke test 均执行了 forward、backward 和保存，stdout 确认各自模式与 threshold=8。Baseline、SW-B、SW-S 最后记录的 loss 分别为 0.1660886、0.1660905、0.1660982。未发现 NaN/Inf、CUDA illegal memory access 或 OOM。日志在 `logs/smoke_{baseline,sw_b,sw_s}.log`，模型在 `results/smoke/playroom/`。

## 7. 7000-step 性能实测

完整字段及未四舍五入值见 [benchmark.csv](results/benchmark.csv)。端到端加速比和 backward kernel 加速比分开计算，定义均为 baseline time / method time。

| 方法 | 端到端 (s) | 7000 步循环 (s) | 端到端 ms/iter | Backward kernel (ms, mean ± sample SD, n=10) | E2E 加速比 | Backward 加速比 | 峰值显存 (MiB)* | GPU 利用率均值* | Gaussian 数 | 最终训练 loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 280.687 | 244 | 40.098 | 16.540 ± 1.553 | 1.000× | 1.000× | 3509 | 77.78% | 1,578,542 | 0.025754 |
| SW-B | 196.928 | 161 | 28.133 | 4.816 ± 1.144 | 1.425× | 3.434× | 4139 | 72.82% | 1,578,311 | 0.026040 |
| SW-S | 250.023 | 213 | 35.718 | 12.642 ± 1.276 | 1.123× | 1.308× | 3515 | 75.73% | 1,578,695 | 0.025557 |

`training_compute_time_s`（逐迭代 CUDA Event 区间求和）为 baseline 201.181 s、SW-B 118.259 s、SW-S 170.870 s。每次迭代 Event 区间均值分别为 28.740 ms、16.894 ms、24.410 ms。CUDA Event 统计包括训练迭代内异步 GPU 工作，不等于 backward kernel 单项耗时。`nvidia-smi` 采样峰值可能低估实际瞬时峰值。

SW-B 在本机这一个 Playroom run 中将端到端时间降低约 29.8%，backward rasterization kernel 均值降低约 70.9%；SW-S 分别降低约 10.9% 和 23.5%。这是每种模式单次正式训练；没有基于多个独立 run 计算运行间标准差。kernel 表中的标准差只描述最后 10 次 profiler 样本，不是 run-to-run 变异。

## 8. 重建质量

官方 `render.py --skip_train` 对每个模型渲染 29 个测试视角，`metrics.py` 评估同一测试集。结果见 [quality_metrics.csv](results/quality_metrics.csv)。

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussian 数 |
|---|---:|---:|---:|---:|
| Baseline | 29.4682 | 0.897077 | 0.287901 | 1,578,542 |
| SW-B | 29.4528 | 0.896906 | 0.286909 | 1,578,311 |
| SW-S | 29.4601 | 0.897522 | 0.287256 | 1,578,695 |

对 baseline，PSNR 最大差异为 0.0154 dB，SSIM 最大绝对差异为 0.00045，LPIPS 最大绝对差异为 0.00099。Gaussian 数量接近但不完全相等。浮点加法不满足结合律，改变归约顺序会改变低位结果；训练中的阈值决策与 densification 也可能放大微小数值差异，因此不预期逐位一致。三种方法的 PSNR、SSIM、LPIPS 与训练 loss 都处于接近水平。

渲染 PNG 和 GT PNG 位于各模型的 `output/playroom/{method}/test/ours_7000/{renders,gt}`。共有 29 个相同测试视角/方法。PNG/PDF 图表在 `figures/`，包含耗时、端到端加速比、backward kernel、显存、质量指标和渲染对比。

## 9. 与论文结果的对照

ARC 论文在 RTX 4090 的多种工作负载上报告 ARC-SW gradient computation 平均加速 2.44×、最高 5.7×，端到端平均加速 1.41×、最高 2.4×；RTX 3060 上报告相应平均值 1.74× 和 1.21×。论文 artifact 将结果定义为 10 次相同配置运行的算术平均。作者仓库还给出 RTX 4090 Playroom 7000 iteration 约 2× 的结果。来源为 [ARC ASPLOS 2025 paper and artifact appendix](https://people.mpi-sws.org/~cgiannoula/assets/publications/ARC_asplos25_full.pdf) 和 [作者代码仓库](https://github.com/Accelsnow/gaussian-splatting-distwar)。本次 RTX 3080 Ti 单场景结果为 SW-B 3.434× backward kernel、1.425× E2E，SW-S 为 1.308×、1.123×。测试对象、GPU、软件栈、计时口径和单场景工作负载不同，不能把它们视为相同实验，也不应强求得到论文的加速倍数。

## 10. 问题处理与 profiling 限制

- Conda 镜像 HTTP 403：改用官方 channel URL 与独立 cache，没有更改服务器全局配置。
- PyTorch / MKL 导入错误：将 MKL 固定为 2023.1.0、NumPy 固定为 1.26.4，CUDA 导入和运算随后通过。
- CUDA Toolkit 求解器选择错误版本：将编译 Toolkit 及 nvcc 固定到 12.1。
- `/usr/bin/time` 不存在：wall-clock 计时改用 `date +%s%N`，保留完整毫秒精度。
- profiler 首次启动缺仓库根目录导致 import 失败：在复现脚本中修正 `sys.path`，并重新完成三个模式的 7000-step独立 profiling。
- 官方 metrics 输出的 JSON schema 与初始采集器预期不同：修正采集器后重新收集表格及图表。
- Nsight Compute 2024.1.1.0 可运行，但三个短 profile 均因 `ERR_NVGPUCTRPERM` / 无权限访问 GPU performance counters 失败（`logs/ncu_*.log`）。因此没有伪造 atomic 数、SM occupancy、memory throughput 或 warp stall 计数。Nsight Systems 不在环境中。PyTorch profiler 的 kernel 时间保存在 CSV 中；完整 Chrome trace JSON 未包含在当前仓库和课程资料包内。已有 kernel 计时不能替代这些硬件计数器。

## 11. 未完成项目和局限性

- 每种模式只完成一次 7000-step 主训练；没有做三次独立重复，因此无运行间均值/标准差。
- SW-B threshold 消融（0、4、8、16、24、32）未执行；DrJohnson 只检查数据，没有训练。
- 由于性能计数器权限限制，未获得原子吞吐、warp stall 和更细粒度 SM / memory throughput 指标。
- 本次只复现 ARC-SW Playroom 软件路径，不包括 ARC-HW、作者其他应用、完整多数据集汇总。
- RTX 3080 Ti 12 GiB 与论文 RTX 4090 环境不同；统一 `--data_device cpu` 的选择也影响端到端耗时。
- 峰值显存与 GPU 利用率为每秒采样估计；阶段拆分中初始化、测试评估和保存时间只依据秒级日志近似估计。

## 12. 可复现命令

在仓库根目录按顺序执行；主 benchmark 包装脚本使用不同输出目录、避免覆盖已完成模型并串行运行：

```bash
./reproduction/scripts/setup_env.sh
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/arc_repro
./reproduction/scripts/download_data.sh
./reproduction/scripts/smoke_test.sh
./reproduction/scripts/run_benchmark.sh
./reproduction/scripts/profile_backward.sh
./reproduction/scripts/evaluate.sh
python reproduction/scripts/plot_results.py
```

单组等价正式训练命令如下：

```bash
BW_IMPLEMENTATION=0 BALANCE_THRESHOLD=8 python train.py -s /root/autodl-tmp/datasets/tandt_db/db/playroom -m output/playroom/baseline --iterations 7000 --test_iterations 7000 --save_iterations 7000 --eval --data_device cpu
BW_IMPLEMENTATION=1 BALANCE_THRESHOLD=8 python train.py -s /root/autodl-tmp/datasets/tandt_db/db/playroom -m output/playroom/sw_b --iterations 7000 --test_iterations 7000 --save_iterations 7000 --eval --data_device cpu
BW_IMPLEMENTATION=2 BALANCE_THRESHOLD=8 python train.py -s /root/autodl-tmp/datasets/tandt_db/db/playroom -m output/playroom/sw_s --iterations 7000 --test_iterations 7000 --save_iterations 7000 --eval --data_device cpu
```
