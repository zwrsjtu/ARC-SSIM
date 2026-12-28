# ARC Stage 1–3 课程 Report 写作总索引

本文保留 Stage 1–3 原资料包的写作摘要。下文的 `data/…`、`reproducibility/…`、`withdrawn_or_audit/…` 和 `missing_materials.md` 是原资料包中的路径，不是当前 GitHub 仓库的目录结构。部分表经过汇总、改名或补充溯源字段，不能仅凭相似文件名视为与原始 CSV 逐列相同。

查阅最终报告各章节、图表和计算公式所对应的仓库文件，请使用[论文数据索引](REPORT_DATA_INDEX.md)。其中也包含本摘要之后补充的 30k 训练、阶段计时和逐视角分析。当前环境快照见 [Stage 1](stage1/environment_info.txt) 和 [Stage 3](stage3/environment_info.txt)；新运行的安装说明见[仓库 README](../README.md)。

**研究主题：** 面向可微渲染的 GPU 并行优化：ARC 的独立复现与算子融合扩展。Stage 1–3 为正式研究范围；Stage 4 Fused Adam 不纳入报告或成果。

## 背景与方法

3DGS用显式Gaussian primitive做快速rasterization和反向优化。多个像素线程向相同Gaussian参数累积梯度时，全局atomicAdd可能成为backward瓶颈。ARC-SW在warp内按地址聚合梯度：SW-B用固定深度Butterfly shuffle，SW-S用leader串行聚合匹配lanes；threshold在warp reduction与直接atomic之间分流。Stage 3接入既有Fused SSIM，优化loss侧局部统计卷积与中间访存，和ARC优化的rasterizer backward属于不同计算阶段。本项目是已有方法的组合复现，不是新算法。

## Stage 1–2：ARC独立复现

- 平台：RTX 3080 Ti、12 GiB、CC 8.6；Python3.11.6 / PyTorch2.1.1 / CUDA12.1 / GCC9.4。来源：reproducibility/environment_info_stage1_2.txt；Stage3另一份快照driver有差异，见missing_materials.md。
- Playroom 1264×832、7000 steps、seed0、threshold8、--eval --data_device cpu。三次独立训练Mean±Sample SD：Baseline **280.674±1.082 s**，SW-B **197.973±1.046 s**，SW-S **249.636±2.961 s**；E2E speedup为1.000× / **1.418×** / **1.124×**。来源：data/arc/arc_playroom_summary.csv，metric=training_time_s，n=3 independent training runs；每run在data/arc/arc_playroom_runs.csv。
- Target backward rasterizer kernel：Baseline **16.524±0.277 ms**，SW-B **4.782±0.014 ms**，SW-S **13.345±0.070 ms**；SW-B **3.455×**，SW-S **1.238×**。来源：data/arc/arc_playroom_summary.csv，metric=backward_rasterization_kernel_time_ms与speedup；n=3 checkpoint profiles、5固定views/checkpoint、独立profiler capture。不是所有7000 iteration平均kernel时间。
- Stage1单次质量：Baseline PSNR29.4682 / SSIM.897077 / LPIPS.287901；SW-B29.4528/.896906/.286909；SW-S29.4601/.897522/.287256。来源：data/arc/raw/stage1_results/quality_metrics.csv。Stage2三run质量统计另存，不能混为一组。
- 固定checkpoint threshold scan：SW-B kernel最佳扫描点16（4.597 ms、3.558×），full backward最佳点12（10.200 ms、2.170×）；SW-S kernel最佳28（10.882 ms、1.502×），full backward最佳32（16.722 ms、1.324×）。来源：data/arc/arc_threshold_sweep.csv，threshold、backward_kernel_mean_ms、full_backward_mean_ms与paired speedups；全部9阈值×2软件mode及baseline；每配置3进程、5视角。不同计时范围的最优点不能混用。
- DrJohnson Stage2训练n=1/method：SW-B E2E1.416×、共同Baseline checkpoint kernel3.362×；SW-S1.124×/1.243×。PSNR约27.0363/27.0279/27.0295。来源：data/cross_scene/arc_cross_scene.csv，scene=drjohnson；训练n=1、固定kernel profile 3进程、33-view quality。
- 完整训练Amdahl：Baseline backward Event占iteration Event **66.73%**，占插桩E2E wall **47.73%**；iteration prediction SW-B1.641×、SW-S1.178×。来源：data/amdahl/arc_amdahl.csv，backward_fraction_*、amdahl_predicted_*和formal_*；按7000个backward Event samples/mode。局部kernel speedup不能直接替代E2E。

## Stage 3：瓶颈、算子融合与消融

- 最终审计固定SW-B checkpoint中，Original SSIM forward+backward约**6.754 ms**，占training-like interval **23.30%**。来源：data/fused_ssim/stage3_bottleneck_per_view.csv及stage3_bottleneck_summary.csv，5固定视角、每指标50 Event samples；比例为视角组件均值之比，不是完整训练逐iteration trace分解。早期错误36.7%已撤回，独立放在withdrawn_or_audit。
- 1264×832 SSIM microbenchmark：forward3.536→0.234 ms（**15.14×**），backward3.014→0.396 ms（**7.62×**），total6.711→0.616 ms（**10.90×**）。来源：data/fused_ssim/ssim_microbenchmark_summary.csv；3独立进程、各100 Event samples、warm-up30；SD是进程均值间sample SD。
- Playroom 2×2训练表（每格7000-step×3独立runs，E2E Mean±Sample SD）：A Baseline **308.767±6.458 s**；B ARC-SW-B **221.675±1.396 s**；C Fused SSIM **255.565±2.522 s**；D ARC+Fused **179.000±1.065 s**。来源：data/factorial/stage3_factorial_summary.csv，training_time_s_mean和training_time_s_sample_sd；四组均为Stage3同批环境，未拼接Stage2 E2E时间。
- D相对A **1.725×**；D相对B **1.238×**，额外耗时下降**19.25%**。加法时间节省预测D=168.472s、实际179.000s，interaction +10.528s，independent SE约4.129s，n=3/group；该小样本不足以宣称明显统计交互。来源：data/factorial/stage3_interaction_analysis.csv，scope=E2E means。
- Stage3质量（mean±run SD）：A PSNR29.4882±.0343、SSIM.897028±.000597、LPIPS.286903±.000445；B29.4643±.1416/.897480±.000345/.286763±.000089；C29.3989±.1284/.897197±.000413/.287700±.000566；D29.4566±.0583/.897789±.000399/.287043±.000639。来源：stage3_factorial_summary.csv质量mean/sample_sd字段；每run先汇总29 test views，再跨3 runs统计。无统计等价性检验。
- 数值检查不是bitwise equality：constant input SSIM absolute error2.262e-4（保留）；Playroom render/GT forward absolute error4.643e-5；Playroom gradient relative L2约6.06e-4、DrJohnson约2.34e-4。来源：data/correctness/ssim_forward_correctness.csv和ssim_gradient_correctness.csv，对应case行。
- 同checkpoint固定工作负载Amdahl预测1.790×，fixed interval A/D实测1.782×。Baseline f_arc=.4284、f_ssim=.1649、local S_arc=3.151、S_ssim=10.299。只适用于同checkpoint五view固定区间，不是完整训练E2E预测。来源：data/amdahl/stage3_amdahl.csv，row=Unified same-checkpoint factorial fixed workload。
- Stage3 DrJohnson：Baseline352.620s、SW-B256.772s、SW-B+Fused209.544s；各方法仅1次训练。质量评估33个测试views；kernel comparison使用共同checkpoint。来源：data/cross_scene/stage3_drjohnson.csv，measurement_scope字段。没有Fused-only DrJohnson条件。

## 个人贡献与局限

个人工作是复现、计时/统计/来源审计、官方Fused SSIM最小接入、correctness与消融、跨场景和Amdahl分析、数据整理。没有改ARC CUDA算法，没有实现ARC-HW，未把Fused Adam纳入成果。主要限制：一个Ampere GPU及有限场景；DrJohnson n=1；固定checkpoint kernel不代表训练全程；VRAM按采样峰值；Nsight Compute权限限制硬件counter；SSIM clamp产生真实有限精度差异。

## 推荐引用

ARC ASPLOS DOI10.1145/3669940.3707238；3DGS DOI10.1145/3592433；Taming 3DGS DOI10.1145/3680528.3687694；Amdahl DOI10.1145/1465482.1465560。当前仓库的完整条目见 [references.bib](references.bib) 和 [references.md](references.md)。
