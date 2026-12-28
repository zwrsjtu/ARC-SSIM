# 最终课程报告的数据索引

本页对应《3D Gaussian Splatting 训练加速：ARC 复现与 SSIM 算子融合》。下列链接均按当前 GitHub 仓库布局给出。报告使用的实验材料已保存在提交 `139292d967aed267697045339544f60207eed0c6`；后续环境、输入校验和文档修复沿用这些历史观测。

这里整理数据位置、统计单位和计算方法，不增加训练或性能测量。`MASTER_SUMMARY.md` 和根数据字典中的 `data/…` 是原报告资料包的路径；在当前仓库查找证据时，以本页链接为准。

## 章节、图表与数据的对应关系

| 报告位置 | 当前仓库文件 | 读取方式与统计单位 |
|---|---|---|
| §3.2、表3：ARC 的7k复现 | [repeated_runs.csv](stage2/results/repeated_runs.csv)、[repeated_runs_summary.csv](stage2/results/repeated_runs_summary.csv) | 按 `method` 汇总 `training_time_s` 和质量指标。每种配置三次从头训练，标准差为运行间样本标准差。 |
| §3.2：内核及完整反传 | [repeated_kernel_profiles.csv](stage2/results/repeated_kernel_profiles.csv)、[repeated_kernel_summary.csv](stage2/results/repeated_kernel_summary.csv) | 每组在各自训练得到的7k模型上固定五个视角测量，再跨三个模型汇总。该表不同于共享同一基线模型的阈值扫描。 |
| §3.2：285项梯度对照 | [gradient_validation.csv](stage2/results/gradient_validation.csv) | 读取 `method`、`threshold`、`view_index`、`relative_l2_error`、`maximum_absolute_error` 和 `finite`。T=8时每种路径有三个进程×五个视角的15项历史观测。空参考目录首次运行会产生五条零误差初始化记录，与归档基线重复对照不同，见[参考初始化说明](stage2/README.md#gradient-reference-initialization)。 |
| §3.3、图3：阈值扫描 | [threshold_ablation.csv](stage2/results/threshold_ablation.csv)、[threshold_latency_by_view.csv](stage2/results/threshold_latency_by_view.csv) | 前者区分完整反传和目标内核，并保留配对进程的加速比；后者用于逐视角选择阈值。只比较已经扫描的阈值。 |
| §3.2：DrJohnson的ARC结果 | [cross_scene_benchmark.csv](stage2/results/cross_scene_benchmark.csv)、[cross_scene_quality.csv](stage2/results/cross_scene_quality.csv)、[cross_scene_fixed_workload.csv](stage2/results/cross_scene_fixed_workload.csv) | 训练每组一次；固定状态内核测量与训练耗时分别报告。 |
| §4.1：课堂Amdahl分析 | [stage2/amdahl_analysis.csv](stage2/results/amdahl_analysis.csv) | 逐方法取 `baseline_backward_fraction_used_for_prediction` 为基线占比f、`full_backward_profile_speedup_vs_baseline` 为完整反传加速比s，按 `1/((1-f)+f/s)` 复算预测值；实测值为 `profile_iteration_event_speedup_vs_baseline`。比较范围是同一插桩迭代Event区间。 |
| §4.1：SSIM占比23.30% | [ssim_bottleneck_audited.csv](stage3/results/ssim_bottleneck_audited.csv)、[ssim_bottleneck_audited_profiler.csv](stage3/results/ssim_bottleneck_audited_profiler.csv) | 组件Event均时与目标内核profiler self time分开。占比为五视角组件均时之和除以固定区间均时，不是完整训练的逐步分解。 |
| §4.4、图4：SSIM微基准 | [ssim_microbenchmark.csv](stage3/results/ssim_microbenchmark.csv)；[rep1](stage3/results/ssim_microbenchmark_corrected_rep1.csv)、[rep2](stage3/results/ssim_microbenchmark_corrected_rep2.csv)、[rep3](stage3/results/ssim_microbenchmark_corrected_rep3.csv) | 按 `resolution` 和 `metric` 区分前向、反向、完整路径。汇总为三个独立进程的均值与样本标准差；`total` 采用独立的完整路径测量。 |
| §4.4、表4：历史数值验证 | [ssim_correctness.csv](stage3/results/ssim_correctness.csv)、[ssim_gradient_validation.csv](stage3/results/ssim_gradient_validation.csv)、[ssim_numerical_audit.csv](stage3/results/ssim_numerical_audit.csv)、[ssim_finite_difference_refined.csv](stage3/results/ssim_finite_difference_refined.csv) | 报告引用这些归档输入与精化差分记录。当前通用验证脚本的合成输入配置另见 [Stage3说明](stage3/README.md#ssim-validation-and-microbenchmark)。 |
| §5.1、图5：统一固定负载 | [factorial_fixed_summary.csv](stage3/results/factorial_fixed_summary.csv) | 按 `group` 和 `metric` 读取 `mean_ms`；误差为五个相机均值间的样本标准差。最终统一内核对照约为17.726/5.626=3.151倍。 |
| §5.1–5.2、表5：7k四组消融与交互项 | [factorial_ablation.csv](stage3/results/factorial_ablation.csv)、[factorial_summary.csv](stage3/results/factorial_summary.csv)、[interaction_analysis.csv](stage3/results/interaction_analysis.csv) | 四组各三次训练。最终报告的Welch区间从逐次运行数据计算，公式见下文；不要把视角或迭代步当作训练重复。 |
| §5.2：固定负载的Amdahl预测 | [amdahl_analysis_v2.csv](stage3/results/amdahl_analysis_v2.csv) | 取 `scope` 为 `Unified same-checkpoint factorial fixed workload (five camera means)` 的行。其他行分别记录较早的组件测量和完整训练的实测比值。 |
| §5.3：DrJohnson融合结果 | [cross_scene_results.csv](stage3/results/cross_scene_results.csv) | 取 `scene=drjohnson`，三种条件各一次训练；没有Fused-only条件。 |
| §6、表6、图6：30k总体计时 | [long_training_runs.csv](final_extension/results/long_training_runs.csv)、[long_training_summary.csv](final_extension/results/long_training_summary.csv) | 只用本批 `baseline`、`arc`、`combined` 三组互相比值。Event、循环墙钟与进程E2E是三个计时范围。 |
| §7、图7左：500步耗时曲线 | [long_training_iteration_timing.csv](final_extension/results/long_training_iteration_timing.csv) | 按 `method` 分别划分1–500、501–1000等不重叠的500步区间，计算 `cuda_event_render_loss_backward_ms` 的算术均值，每组60个点。 |
| §7、表7、图7右：六个5k区间 | [long_training_intervals.csv](final_extension/results/long_training_intervals.csv)、[逐步记录](final_extension/results/long_training_iteration_timing.csv) | 按1–5000、5001–10000等连续区间计算各组Event均值。表7报告均时和比值；图7右以区间结束步数为横轴，堆叠A−B与B−D，柱高为A−D，单位为ms/step。 |
| §8.1、表8、图8：7k/15k/30k质量 | [long_training_quality.csv](final_extension/results/long_training_quality.csv) | 同一批30k训练中保存的三个检查点，不能与独立7k消融批混合统计。图8以训练步数为横轴。 |
| §8.2：检查点时间说明 | [training_scalars.csv](final_extension/results/training_scalars.csv)、[time_to_quality.csv](final_extension/results/time_to_quality.csv)、[30k数据字典](final_extension/DATA_DICTIONARY.md) | 报告使用评估前损失scalar相对首步的时间戳；旧tqdm列保留原值，其混合计时口径见下文。 |
| §8.3、图9：逐视角差异 | [long_training_per_view_quality.csv](final_extension/results/long_training_per_view_quality.csv) | 取 `iteration=30000`，按 `camera_id` 配对计算组合减基线、组合减ARC的差值，再计算均值、中位数和正负方向计数。 |
| §9、图10：共同视角的渲染图 | [image_manifest.csv](final_extension/images/playroom_30k/image_manifest.csv) 和同目录PNG | 视角00009、00007、00005按基线PSNR的低位、中位、高位选择。manifest记录原图来源和哈希。 |

## 关键计算口径

### 课堂Amdahl预测

预测中的f取优化前基线的反传占比，即 `baseline_backward_fraction_used_for_prediction`。`backward_fraction_of_iteration_event_time` 则记录每种方法自身的占比，SW-B和SW-S行的这个值已经受优化影响。

以SW-B为例，基线占比为0.667312999，完整反传加速比为2.411288258，代入 `1/((1-f)+f/s)` 得1.640871倍，即报告中的1.641倍。若误用SW-B自身的0.443070446，会得到1.350114倍。预测与实测1.601004倍均指插桩运行的迭代Event区间，不是正式训练的进程E2E加速比。

### 加速比与额外省时

以A、B、C、D分别表示Baseline/Torch、ARC/Torch、Baseline/Fused、ARC/Fused，T为同批对应范围的平均耗时：

- D相对A的加速比为 `T_A / T_D`；D相对B的加速比为 `T_B / T_D`。
- 在ARC上接入Fused的省时比例为 `(T_B - T_D) / T_B`，不能用加速比减1替代。
- 7k使用 `factorial_ablation.csv` 的 `training_time_s`；30k使用 `long_training_runs.csv` 的 `e2e_training_time_s`。两批各用自己的基线。

按归档未舍入值计算，7k组合为1.724956倍、额外省时19.251108%；30k组合为1.518605倍、额外省时15.780565%。

### 四组交互项与小样本区间

从7k逐次运行表按组计算均值、样本标准差s和运行数n：

```text
I = mean(T_A) - mean(T_B) - mean(T_C) + mean(T_D)
v_g = s_g^2 / n_g
SE = sqrt(sum(v_g))
df = sum(v_g)^2 / sum(v_g^2 / (n_g - 1))
95% CI = I ± t_(0.975, df) * SE
```

该区间以运行独立及组内近似正态为条件。结果为I=10.527661秒、SE=4.129010秒、df=2.931448、区间[-2.788251, 23.843573]秒。归档的阶段分析表与最终报告的补充计算各自保留；复核这个区间应从12次训练的原始行重新计算。

### 阶段计时与差额

将单步 `cuda_event_render_loss_backward_ms` 求和后除以1000，得到Event累计秒数E。报告式（7）为 `R = T_loop - E`；§9.1的6.85秒使用的则是两组 `T_E2E - E` 之差。后者重算为6.854809秒，不能替换成循环残差之差。

图7左图的曲线按不重叠500步区间求均值；表7和图7右图按六个5000步区间计算，加速比和绝对省时使用未舍入均值。三组各训练一次，两种粒度都描述同一次训练内部的变化，90,000条逐步记录不是90,000次独立训练。

### 检查点时间与质量

归档的 `time_to_quality.csv` 取tqdm在对应步数的最后一条显示。本次7k和15k的末次刷新已包含该步评估与保存；30k进度条在末次评估前关闭，因此这列不能统一称为“评估前时间”，也不能直接当作首次达到某项质量的时间。

报告§8.2读取 `training_scalars.csv` 中 `tag=train_loss_patches/total_loss` 的 `wall_time_epoch_s`，分别用7k、15k、30k的值减去同组第1步值。该时间位于当步评估前，包含此前各步的执行和评估开销。图8据此保留训练步数横轴，未改写原始tqdm列。

逐视角PSNR在30k按相机配对后，D−A均值为+0.170491 dB，中位数为+0.002232 dB，15个视角为正、14个为负。29个视角用于描述这次训练的分布，不能替代多次独立训练。

## 历史材料与当前运行入口

- 新训练、渲染和评估使用[根README](../README.md)、[Stage3 README](stage3/README.md)及[30k README](final_extension/README.md)。
- `MASTER_SUMMARY.md` 和 `DATA_DICTIONARY.md`保留原资料包的文件命名。包内加工表和当前阶段CSV有时列名或组织方式不同，不能只更换路径就视为同一个文件。
- Stage2 Amdahl的插桩补丁未包含在仓库中。已有汇总可用于核对报告中的算术，旧runner不能原样重新生成该批测量；本次文档整理没有重建插桩。
- 当前SSIM验证命令用于验证当前环境与实现。输入尺寸、随机状态和有限差分配置应按[验证来源说明](stage3/README.md#ssim-validation-and-microbenchmark)读取，不要求新输出逐项等于历史表格。

本页的数值核对只需要读取已提交CSV。完整训练和重新测量CUDA性能才需要数据集、模型和GPU；两者的入口与材料范围分别列出。
