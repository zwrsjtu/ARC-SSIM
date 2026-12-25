# CUDA 源码核对：Adaptive Reduction 实际路径

核对的文件是 `submodules/diff-gaussian-rasterization/cuda_rasterizer/backward.cu`，内容对应已固定的 DISTWAR submodule commit `04ceb4d99cb5914cd0a3939793fe5693e961c6dd`。以下不是算法改写，而是对该 commit 的逐行观察。

## 环境变量读取与缓存

- `BACKWARD::render` 的全局静态状态 `ct`、`balance_threshold`、`bw_impl` 在 1081–1083 行定义。
- 首次调用（`ct == 1`）时，在 1105–1119 行通过 `std::getenv` 和 `std::atoi` 读取 `BALANCE_THRESHOLD` 与 `BW_IMPLEMENTATION`。缺失时两个局部选择分别默认为 threshold=0、mode=0；读取后写入全局变量，后续调用不再读取。
- threshold 只写了 `assert(balance_threshold <= 32)`，没有显式下界检查。由于变量是 unsigned，负数经 `atoi` 后转成很大的 unsigned，从而不会满足正常归约条件。因此源码预期有效区间为 `[0,32]`，但这不是完整的运行时范围校验。
- 1105–1119 行意味着在同一进程首次 backward 后再修改 shell 环境变量无效。每一个 mode/threshold 配置必须启动新进程。
- 1125–1192 行分发 mode 0/1/2 到原始、butterfly、serialized kernel。mode 0 不向 kernel 传 threshold。主机代码仍打印读取到的 threshold（1203–1205 行），但对 baseline 无效。

## Active lane 与 SW-S 条件

`atomred_vec` 位于 401–446 行，serialized kernel 在 629 行调用它。serialized kernel 仍在 534–553 行以 `continue` 排除已完成像素、超出贡献区间、无效高斯及 alpha 太小的 lane。只有剩余的 lane 到达 `atomred_vec`。函数在 405 行以 `__match_any_sync(__activemask(), idx)` 取得当前执行 lane 中 idx 相同的 mask；408 行的 `same_ct=popc(same_mask)` 是同一 `global_id` 的活跃 lane 数，不是整个 block 的像素数，也不计已经 `continue` 的 lane。

当 `same_ct >= balance_threshold`（413 行）时，最低 lane ID（415 行）作为 leader。leader 按 `__ffs` 找到同一 mask 中的其余 lane，逐个通过二 lane `__shfl_sync` 累加 9 个梯度值（422–433 行），最后由 leader 为该 Gaussian 的 9 个目标地址各发一个 `atomicAdd`（435–440 行）。条件不满足时，当前有效 lane 对 9 个目标地址分别执行原子更新（441–444 行）。

## Active lane 与 SW-B 条件

Butterfly kernel 在 723–748 行不再让部分 pixel lane 因逐个 `continue` 离开本轮，而是设置 `skip`。751 行 `active_ct = popc(ballot(active_mask, !skip))` 计数当前 warp 中确实有梯度贡献的 lane 数；贡献为零的 lane 在 801–807 行把各分量设为 0。这个 `active_ct` 是有效贡献数量。

812 行的完整判断是：

```text
match_any(active_mask, global_id) == 0xffffffff
AND
active_ct >= balance_threshold
```

第一项要求 `__match_any_sync` 返回完整 32-bit warp mask，也就是参与该同步的整个 warp 都匹配同一个 `global_id`。第二项检查有效贡献 lane 数。满足后，814–825 行对 9 个向量分量执行 offsets 16、8、4、2、1 的 butterfly `shfl_down`，828–838 行只由 lane 0 为该 Gaussian 发 9 个原子更新。不满足时，839–849 行每个 `!skip` lane 直接做原子更新。

这与 SW-S 的匹配语义不同：SW-S 只统计当前执行路径中同地址的 lane；SW-B 的归约分支必须满足完整 warp 地址匹配，同时有效贡献数达到阈值。SW-B 的 skip lane 以零值参与 butterfly，但不进入 `active_ct`。

就该 kernel 的具体索引方式，还要注意一个实现细节：SW-B 在每个 `j` 迭代中读取 `global_id = collected_id[j]`，而 `j` 对整个 block 的线程相同，且该值来自 shared-memory 中按 `j` 索引的同一个元素。配置的 tile 为 16×16=256 线程，`active_ct == 0` 的 `continue` 是 warp-uniform；因此在当前完整 warp 路径中，`__match_any_sync(..., global_id)` 通常天然得到 `0xffffffff`。也就是说，源码确有额外的 full-warp match 判据，但不能据此假定本 workload 有大量 lane 因地址不匹配而退出；在该特化路径里阈值主要由有效贡献数决定。这个判断来自索引和控制流，不是从未获取的硬件计数器推导出来的。

## 边界 threshold 的实际含义

| Threshold | SW-S | SW-B |
|---:|---|---|
| 0 | `atomred_vec` 只在有效贡献路径被调用；`same_ct >= 0` 恒真，所以 singleton 也走归约分支。singleton 没有 peer shuffle，仍由它自己执行 9 次 atomic，只有 match/popcount/branch 等额外工作。 | 若完整 warp mask 匹配且 `active_ct > 0`，即进入 butterfly；没有有效 lane 时 752 行先统一 continue。少量有效 lane 的情况下其余零值仍参与 shuffle，所以可能付出归约成本而减少不了多少 atomic。 |
| 32 | 仅 32 个活跃 lane 都写同一 idx 的组满足 SW-S 条件；更小的组走 direct atomic。 | 要求完整 warp 匹配，并且 `active_ct == 32`；有任意一个 skip lane 时阈值不满足并回退 direct atomic。 |
| 1–31 | 至少该数量的同 idx 活跃调用 lane 才进入串行归约。 | 至少该数量的有效贡献 lane，且另外必须全 warp `global_id` 匹配，才进入 butterfly。 |

对于两个优化 kernel，“阈值不满足”均回退到源码中的直接 `atomicAdd` 路径。Baseline 使用单独的 `renderCUDABW_original` kernel，阈值对它不起作用。README 称默认 threshold=8，而当前这个源码 commit 首次调用时实际默认为 0；实验命令都显式传入阈值。

## 三种模式伪代码

```text
Baseline (mode 0)
  for every pixel and every valid contributing Gaussian:
    compute gradient vector
    atomicAdd each of the 9 gradient components to global memory
```

```text
SW-B (mode 1)
  for each Gaussian position j in the tile:
    every lane marks skip or computes its 9 gradient components (skip => zeros)
    active_count = warp popcount(!skip)
    if all 32 participating lanes have the same Gaussian id
       and active_count >= threshold:
      butterfly sum each component at offsets 16, 8, 4, 2, 1
      lane 0 atomicAdds the 9 sums
    else:
      each non-skip lane atomicAdds its own 9 components
```

```text
SW-S (mode 2)
  for each valid (non-skipped) pixel/Gaussian contribution:
    compute 9 gradient components
    same_mask = active lanes with this Gaussian id
    if popcount(same_mask) >= threshold:
      leader = least set lane id
      leader sequentially shuffles each peer's 9 values and accumulates them
      leader atomicAdds the 9 sums
    else:
      each active lane atomicAdds its own 9 components
```

## 源码可支持与不能支持的结论

源码能证实：SW-B 固定做五轮 butterfly shuffle，且要求完整 warp 地址匹配；SW-S 的 leader 依次处理同地址 peer；两者阈值不满足时都回退到原子更新。因而 butterfly 的归约树深度为 `log2(32)=5`，SW-S leader 的 peer 处理次数随同地址 lane 数线性增加。CUDA 源码本身不能给出真实场景里每次迭代的 warp 地址冲突直方图、SM occupancy、原子事务数或 stall 数；如果 GPU 计数器仍被驱动策略拒绝，这些只能留作未测量，不能由 kernel 时间反推成硬件计数器结果。

论文将大量原子请求、warp 内地址局部性和每次归约 active-lane 数的波动作为 ARC-SW 的动机，并以 balancing threshold 在 SM warp reduction 与 L2 ROP atomic 之间分流。论文说明阈值最优点随 workload 变化，过低与过高可能分别让请求偏向归约路径或 ROP；这为本次阈值结果提供解释框架，但本次只能用 RTX 3080 Ti 上的时延测量验证，不能测量内部 ROP 争用或 LSU stalls。[ARC ASPLOS 2025, §3.1–3.2, §4.4, §5.5, §7.2](https://people.mpi-sws.org/~cgiannoula/assets/publications/ARC_asplos25_full.pdf)。
