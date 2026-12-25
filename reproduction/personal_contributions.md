# 个人贡献与来源边界

## 原作者已有贡献

1. ARC/DISTWAR 作者提出 warp-level adaptive atomic reduction，并提供 Baseline、SW-B butterfly、SW-S serialized CUDA 软件实现。本项目复现已有实现；没有提出或修改归约算法，也没有实现 ARC-HW。
2. 3DGS 作者提供 Gaussian 表示、可微 rasterization、训练流程和场景格式。
3. Taming 3DGS/Fused SSIM 作者提供 Fused SSIM CUDA operator；本项目没有发明 SSIM 或该融合算法。

## 本项目完成的工作

1. 在 RTX 3080 Ti 上配置、编译和验证 ARC 软件实现及官方扩展，记录 commit、环境、命令和日志。
2. 完成 Playroom Baseline/SW-B/SW-S 三次独立训练；固定 checkpoint threshold sweep 与梯度比较；DrJohnson ARC 训练/评估；多范围 Amdahl 分析。
3. 只将官方 Fused SSIM 接入 ARC loss，提供 torch/fused 后端开关；保留 loss 数学形式、densification、optimizer 与 rasterizer。
4. 完成 SSIM forward/backward correctness、四种分辨率 operator microbenchmark、固定 checkpoint component measurement、Playroom 2×2 ARC × SSIM backend 三次重复实验、DrJohnson 单次跨场景对照。
5. 汇总真实测量，估计交互效应和固定工作负载 Amdahl 模型；保留数值差异、早期错误计时和失败日志。
6. 本次进行课程资料的数据核验、CPU TensorBoard 提取、图像选择和归档。

Stage 4 Fused Adam 不属于本资料包的研究主线。本项目没有声称发明 ARC、Fused SSIM 或新优化算法。
