# ARC CUDA 关键源码摘录与索引

来源为作者 DISTWAR / ARC-SW Rasterizer，不是本项目编写的算法。`submodules/diff-gaussian-rasterization/cuda_rasterizer/backward.cu`；submodule commit `04ceb4d99cb5914cd0a3939793fe5693e961c6dd`。每行含原仓库行号。

## Baseline：直接 atomicAdd

`renderCUDABW_original<C>` 从 857 行定义；每个有效 pixel/Gaussian contribution 对颜色、2D mean、conic 和 opacity 目标直接累加：

```cuda
 975 | 				const float dL_dchannel = dL_dpixel[ch];
 976 | 				dL_dalpha += (c - accum_rec[ch]) * dL_dchannel;
 977 | 				// Update the gradients w.r.t. color of the Gaussian.
 978 | 				// Atomic, since this pixel is just one of potentially
 979 | 				// many that were affected by this Gaussian.
 980 | 				atomicAdd(&(dL_dcolors[global_id * C + ch]), dchannel_dcolor * dL_dchannel);
 981 | 			}
 982 | 			dL_dalpha *= T;
 983 | 			// Update last alpha (to be used in the next iteration)
 984 | 			last_alpha = alpha;
 985 |
 986 | 			// Account for fact that alpha also influences how much of
 987 | 			// the background color is added if nothing left to blend
 988 | 			float bg_dot_dpixel = 0;
 989 | 			for (int i = 0; i < C; i++)
 990 | 				bg_dot_dpixel += bg_color[i] * dL_dpixel[i];
 991 | 			dL_dalpha += (-T_final / (1.f - alpha)) * bg_dot_dpixel;
 992 |
 993 |
 994 | 			// Helpful reusable temporary variables
 995 | 			const float dL_dG = con_o.w * dL_dalpha;
 996 | 			const float gdx = G * d.x;
 997 | 			const float gdy = G * d.y;
 998 | 			const float dG_ddelx = -gdx * con_o.x - gdy * con_o.y;
 999 | 			const float dG_ddely = -gdy * con_o.z - gdx * con_o.y;
1000 |
1001 | 			// Update gradients w.r.t. 2D mean position of the Gaussian
1002 | 			atomicAdd(&dL_dmean2D[global_id].x, dL_dG * dG_ddelx * ddelx_dx);
1003 | 			atomicAdd(&dL_dmean2D[global_id].y, dL_dG * dG_ddely * ddely_dy);
1004 |
1005 | 			// Update gradients w.r.t. 2D covariance (2x2 matrix, symmetric)
1006 | 			atomicAdd(&dL_dconic2D[global_id].x, -0.5f * gdx * d.x * dL_dG);
1007 | 			atomicAdd(&dL_dconic2D[global_id].y, -0.5f * gdx * d.y * dL_dG);
1008 | 			atomicAdd(&dL_dconic2D[global_id].w, -0.5f * gdy * d.y * dL_dG);
1009 |
1010 | 			// Update gradients w.r.t. opacity of the Gaussian
1011 | 			atomicAdd(&(dL_dopacity[global_id]), G * dL_dalpha);
1012 | 		}
```

## SW-S：同地址匹配与 leader 串行归约

`atomred_vec`（401–446）由 serialized kernel 在 629 行调用。活动 warp 内以 `__match_any_sync` 匹配同一目标，popcount 得到匹配 lane 数；达 threshold 后最低 lane 做 leader，逐 peer shuffle 并串行累加各分量，leader 对每个目标发一次 atomic。否则匹配 lane 分别直接 atomic。

```cuda
 399 | // DISTWAR - serialized atomic reduction (SW-S)
 400 | template<typename ATOM_T>
 401 | __device__ void atomred_vec(size_t idx, ATOM_T** ptr, ATOM_T *val, size_t len, unsigned balance_threshold) {
 402 |     unsigned laneId = (threadIdx.y * blockDim.x + threadIdx.x) & 31;
 403 |
 404 | 	// a mask of threads in the warp updating the same primitive
 405 |     unsigned same_mask = __match_any_sync(__activemask(), idx);
 406 |
 407 | 	// number of threads in the warp updating the same primitive
 408 |     unsigned same_ct = __popc(same_mask);
 409 |
 410 | 	/* if number of threads updating current
 411 | 	primitive exceeds balance threshold, perform
 412 | 	serialized warp level reduction */
 413 |     if (same_ct >= balance_threshold) {
 414 | 		// thread with lowest id becomes the leader
 415 | 		unsigned leader = __ffs(same_mask) - 1;
 416 |
 417 | 		// leader does not fetch from itself
 418 | 		same_mask &= ~(1 << leader);
 419 |
 420 | 		/* leader fetch and accumulate all parameters
 421 |     	from threads updating the same primitive */
 422 |         while (same_mask) {
 423 |             unsigned target_lane = __ffs(same_mask) - 1;
 424 |             if (laneId == leader || laneId == target_lane) {
 425 |                 unsigned sync_mask = (1 << leader) | (1 << target_lane);
 426 |
 427 |                 for (unsigned i = 0; i < len; ++i) {
 428 |                     val[i] += __shfl_sync(sync_mask, val[i], target_lane);
 429 |                 }
 430 |             }
 431 |
 432 |             same_mask &= ~(1 << target_lane);
 433 |         }
 434 |
 435 | 		// leader sends an atomicAdd per parameter
 436 |         if (laneId == leader) {
 437 |             for (unsigned i = 0; i < len; ++i) {
 438 |                 atomicAdd(ptr[i], val[i]);
 439 |             }
 440 |         }
 441 |     } else { // balance threshold not met, update normally
 442 |         for (unsigned i = 0; i < len; ++i) {
 443 |             atomicAdd(ptr[i], val[i]);
 444 |         }
 445 |     }
 446 | }
```

```cuda
 615 |
 616 | 			float atom_vals[9] = {
 617 | 				dmeanX,
 618 | 				dmeanY,
 619 | 				dconicX,
 620 | 				dconicY,
 621 | 				dconicW,
 622 | 				dopacity,
 623 | 				dcolors[0],
 624 | 				dcolors[1],
 625 | 				dcolors[2]
 626 | 			};
 627 |
 628 | 			// DISTWAR - perform all atomic updates using serialized atomic reduction (SW-S)
 629 | 			atomred_vec(global_id, atom_ptrs, atom_vals, 9, balance_threshold);
 630 | 		}
 631 | 	}
 632 | }
```

## SW-B：Butterfly Shuffle

Contribution-invalid lane 以 `skip` 标记并将梯度设为零。`active_ct` 是当前高斯下没有 skip 的有效贡献 lane 数。归约要求目标 match mask 为完整 32-lane mask 且 `active_ct >= balance_threshold`。符合条件时以 16、8、4、2、1 五轮 shuffle 归约，由 lane 0 原子写回 9 个梯度分量；否则有效 lane 直接 atomic。

```cuda
 749 | 			// DISTWAR - after alpha copmutation, check if there is any active thread
 750 | 			//           if there is no active thread, all threads skip to next iteration
 751 |             int active_ct = __popc(__ballot_sync(__activemask(), !skip));
 752 | 			if (active_ct == 0) continue;
```

```cuda
 809 | 			// DISTWAR - butterfly reduction (SW-B) can only be performed if
 810 | 			//			 all 32 threads are updating the same gaussian (global_id)
 811 | 			//			 and the number of active threads exceeds the preset balance threshold
 812 | 			if (__match_any_sync(__activemask(), global_id) == 0xFFFFFFFF && active_ct >= balance_threshold) {
 813 |
 814 | 				// DISTWAR - gather the gradient updates to thread 0 with butterfly reduction
 815 |                 for (int offset = 16; offset >= 1; offset /= 2) {
 816 |                     dmeanX += __shfl_down_sync(0xFFFFFFFF, dmeanX, offset);
 817 |                     dmeanY += __shfl_down_sync(0xFFFFFFFF, dmeanY, offset);
 818 |                     dconicX += __shfl_down_sync(0xFFFFFFFF, dconicX, offset);
 819 |                     dconicY += __shfl_down_sync(0xFFFFFFFF, dconicY, offset);
 820 |                     dconicW += __shfl_down_sync(0xFFFFFFFF, dconicW, offset);
 821 |                     dopacity += __shfl_down_sync(0xFFFFFFFF, dopacity, offset);
 822 | 					dcolors[0] += __shfl_down_sync(0xFFFFFFFF, dcolors[0], offset);
 823 | 					dcolors[1] += __shfl_down_sync(0xFFFFFFFF, dcolors[1], offset);
 824 | 					dcolors[2] += __shfl_down_sync(0xFFFFFFFF, dcolors[2], offset);
 825 |                 }
 826 |
 827 | 				// DISTWAR - thread 0 sends the reduced gradient updates with atomicAdd
 828 |                 if (laneId == 0) {
 829 |                     atomicAdd(&(dL_dmean2D[global_id].x), dmeanX);
 830 |                     atomicAdd(&(dL_dmean2D[global_id].y), dmeanY);
 831 |                     atomicAdd(&(dL_dconic2D[global_id].x), dconicX);
 832 |                     atomicAdd(&(dL_dconic2D[global_id].y), dconicY);
 833 |                     atomicAdd(&(dL_dconic2D[global_id].w), dconicW);
 834 |                     atomicAdd(&(dL_dopacity[global_id]), dopacity);
 835 | 					atomicAdd(&(dL_dcolors[global_id * C + 0]), dcolors[0]);
 836 | 					atomicAdd(&(dL_dcolors[global_id * C + 1]), dcolors[1]);
 837 | 					atomicAdd(&(dL_dcolors[global_id * C + 2]), dcolors[2]);
 838 |                 }
 839 |             } else if (!skip) {		// DISTWAR - SW-B condition not met, update gradients normally
 840 |                 atomicAdd(&(dL_dmean2D[global_id].x), dmeanX);
 841 |                 atomicAdd(&(dL_dmean2D[global_id].y), dmeanY);
 842 |                 atomicAdd(&(dL_dconic2D[global_id].x), dconicX);
 843 |                 atomicAdd(&(dL_dconic2D[global_id].y), dconicY);
 844 |                 atomicAdd(&(dL_dconic2D[global_id].w), dconicW);
 845 |                 atomicAdd(&(dL_dopacity[global_id]), dopacity);
 846 | 				atomicAdd(&(dL_dcolors[global_id * C + 0]), dcolors[0]);
 847 | 				atomicAdd(&(dL_dcolors[global_id * C + 1]), dcolors[1]);
 848 | 				atomicAdd(&(dL_dcolors[global_id * C + 2]), dcolors[2]);
 849 |             }
```

## 环境变量缓存及 dispatch

`BACKWARD::render` 第一次调用时读取并缓存 env vars；源码 threshold 默认 0，实验显式指定。比较符 `>=`。Mode 0 Baseline、1 Butterfly、2 Serialized。

```cuda
1081 | unsigned ct = 0;
1082 | unsigned balance_threshold = 9999999;
1083 | unsigned bw_impl = 9999999;
1084 |
1085 | void BACKWARD::render(
1086 | 	const dim3 grid, const dim3 block,
1087 | 	const uint2* ranges,
1088 | 	const uint32_t* point_list,
1089 | 	int W, int H,
1090 | 	const float* bg_color,
1091 | 	const float2* means2D,
1092 | 	const float4* conic_opacity,
1093 | 	const float* colors,
1094 | 	const float* final_Ts,
1095 | 	const uint32_t* n_contrib,
1096 | 	const float* dL_dpixels,
1097 | 	float3* dL_dmean2D,
1098 | 	float4* dL_dconic2D,
1099 | 	float* dL_dopacity,
1100 | 	float* dL_dcolors)
1101 | {
1102 |     ++ct;
1103 |     bool pt = ct >= 10000 && ct <= 10000;
1104 |
1105 | 	if (ct == 1) {
1106 | 		char * balance_threshold_str = std::getenv("BALANCE_THRESHOLD");
1107 | 		balance_threshold = 0;
1108 | 		if (balance_threshold_str != nullptr) {
1109 | 			balance_threshold = std::atoi(balance_threshold_str);
1110 | 			assert(balance_threshold <= 32);
1111 | 		}
1112 |
1113 | 		char * bw_impl_str = std::getenv("BW_IMPLEMENTATION");
1114 | 		bw_impl = 0;
1115 | 		if (bw_impl_str != nullptr) {
1116 | 			bw_impl = std::atoi(bw_impl_str);
1117 | 			assert(bw_impl <= 4);
1118 | 		}
1119 | 	}
```

```cuda
1125 | 	switch(bw_impl) {
1126 | 		case 0:
1127 | 		if (ct == 1) {
1128 | 			std::cout << "BW IMPLEMENTATION: ORIGINAL (no optimization)\n";
1129 | 		}
1130 | 		renderCUDABW_original<NUM_CHANNELS> <<<grid, block >>>(
1131 | 			ranges,
1132 | 			point_list,
1133 | 			W, H,
1134 | 			bg_color,
1135 | 			means2D,
1136 | 			conic_opacity,
1137 | 			colors,
1138 | 			final_Ts,
1139 | 			n_contrib,
1140 | 			dL_dpixels,
1141 | 			dL_dmean2D,
1142 | 			dL_dconic2D,
1143 | 			dL_dopacity,
1144 | 			dL_dcolors
1145 | 		);
1146 | 		break;
1147 |
1148 | 		case 1:
1149 | 		if (ct == 1) {
1150 | 			std::cout << "BW IMPLEMENTATION: BUTTERFLY (SW-B)\n";
1151 | 		}
1152 | 		renderCUDABW_butterfly<NUM_CHANNELS> <<<grid, block >>>(
1153 | 			ranges,
1154 | 			point_list,
1155 | 			W, H,
1156 | 			bg_color,
1157 | 			means2D,
1158 | 			conic_opacity,
1159 | 			colors,
1160 | 			final_Ts,
1161 | 			n_contrib,
1162 | 			dL_dpixels,
1163 | 			dL_dmean2D,
1164 | 			dL_dconic2D,
1165 | 			dL_dopacity,
1166 | 			dL_dcolors,
1167 | 			balance_threshold
1168 | 		);
1169 | 		break;
1170 |
1171 | 		case 2:
1172 | 		if (ct == 1) {
1173 | 			std::cout << "BW IMPLEMENTATION: SERIALIZED (SW-S)\n";
1174 | 		}
1175 | 		renderCUDABW_serialized<NUM_CHANNELS> <<<grid, block >>>(
1176 | 			ranges,
1177 | 			point_list,
1178 | 			W, H,
1179 | 			bg_color,
1180 | 			means2D,
1181 | 			conic_opacity,
1182 | 			colors,
1183 | 			final_Ts,
1184 | 			n_contrib,
```

## 证据边界

Threshold 数据来自固定 checkpoint/相机的真实计时，路径条件来自源码。Nsight Compute 因 `ERR_NVGPUCTRPERM` 无权限；没有报告 atomic transaction、occupancy、warp stall 或硬件带宽。当前 kernel 对同一 `j` 使用相同 `collected_id[j]`，所以 SW-B full-warp 地址条件在此控制流中通常成立；这不是一般地址匹配比例测量。
