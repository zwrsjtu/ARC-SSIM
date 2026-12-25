# 源码与实现核验

## ARC

固定 Rasterizer 子模块 commit 为 04ceb4d99cb5914cd0a3939793fe5693e961c6dd，源码位于 submodules/diff-gaussian-rasterization/cuda_rasterizer/backward.cu。renderCUDABW_original 对有效 pixel/Gaussian 贡献直接 atomicAdd；SW-S 通过 atomred_vec 匹配同地址 peers 后由 leader 串行 shuffle 和累加；SW-B 使用 5 轮 Butterfly shuffle 后由 lane 0 写回。两种软件分支都在自身条件未满足时回退到有效 lane 逐个 atomic。环境变量在首次 backward 读取并缓存，切换 mode 需要独立进程。

Stage 2 threshold sweep 使用固定训练后的 Playroom checkpoint，不是训练中的动态阈值搜索。每个 mode/threshold 启动 3 个进程，5 个固定视角，每视角 20 次 warm-up 和 50 次 CUDA Event 样本；target kernel 另起 profiler capture。SW-B target kernel 最低扫描点为 16，full backward 最低点为 12；SW-S kernel 最低点为 28，full backward 最低点为扫描端点 32。

## SSIM

Original SSIM 使用 11×11 Gaussian grouped conv2d 计算 x/y 局部统计量并取 SSIM map 均值。Fused SSIM 上游源码使用 separable 11-tap Gaussian、16×16 tile 与 5-pixel halo；shared memory 缓存输入 tile 和五种 horizontal partial moments，forward CUDA kernel 内完成两 pass、局部统计和 SSIM map。Backward 有独立 fused CUDA kernel。这里只依据源码说明融合方式，没有推断缓存命中率。

## Stage 3 patch

个人接入以 source/stage3_integration.diff 为准，它是 Stage 3 保存的 patch。当前 worktree 后来包含 Stage 4 修改；整个当前 worktree diff 没有被误当作 Stage 3 工作。Fused SSIM upstream 源和 ARC Rasterizer 算法均未修改。

## 性能计数边界

Stage 2 三个训练 checkpoint 的五视角 profiler target kernel 汇总 SW-B 为 3.455×；Stage 3 factorial 固定 checkpoint 的 Baseline 17.988 ms / SW-B 5.4244 ms，约 3.316×。固定 checkpoint component profile、训练 Event、loop wall 和 E2E wall 口径不同。Nsight Compute 记录 ERR_NVGPUCTRPERM，因此没有报告硬件 atomic 数、occupancy、warp stall 或带宽。
