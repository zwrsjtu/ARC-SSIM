# Fused SSIM 关键源码摘录

Upstream checkout：`reproduction/stage3/vendor/fused-ssim`，commit `a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38`；上游 CUDA 算法未改。本项目的 ARC 训练接入 diff 单独保存在 `stage3_integration.diff`。

## 原始 3DGS PyTorch SSIM

`utils/loss_utils.py` 使用 sigma=1.5 的 11-tap Gaussian 外积形成 11×11 grouped convolution，padding=5 零填充；卷积得到均值/二阶矩/交叉矩，按 C1=0.01²、C2=0.03² 计算 SSIM map 并取均值。

```python
  23 | def gaussian(window_size, sigma):
  24 |     gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
  25 |     return gauss / gauss.sum()
  26 |
  27 | def create_window(window_size, channel):
  28 |     _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
  29 |     _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
  30 |     window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
  31 |     return window
  32 |
  33 | def ssim(img1, img2, window_size=11, size_average=True):
  34 |     channel = img1.size(-3)
  35 |     window = create_window(window_size, channel)
  36 |
  37 |     if img1.is_cuda:
  38 |         window = window.cuda(img1.get_device())
  39 |     window = window.type_as(img1)
  40 |
  41 |     return _ssim(img1, img2, window, window_size, channel, size_average)
  42 |
  43 | def _ssim(img1, img2, window, window_size, channel, size_average=True):
  44 |     mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
  45 |     mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
  46 |
  47 |     mu1_sq = mu1.pow(2)
  48 |     mu2_sq = mu2.pow(2)
  49 |     mu1_mu2 = mu1 * mu2
  50 |
  51 |     sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
  52 |     sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
  53 |     sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2
  54 |
  55 |     C1 = 0.01 ** 2
  56 |     C2 = 0.03 ** 2
  57 |
  58 |     ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
  59 |
  60 |     if size_average:
  61 |         return ssim_map.mean()
  62 |     else:
  63 |         return ssim_map.mean(1).mean(1).mean(1)
```

## Fused SSIM tile 和 halo

`ssim.cu` 的 block 为 16×16，halo=5；Gaussian taps 在 constant memory。Shared tile 中加载 x/y 的共同邻域。

```cuda
  12 | __constant__ float cGauss[11] = {
  13 |     0.001028380123898387f,
  14 |     0.0075987582094967365f,
  15 |     0.036000773310661316f,
  16 |     0.10936068743467331f,
  17 |     0.21300552785396576f,
  18 |     0.26601171493530273f,
  19 |     0.21300552785396576f,
  20 |     0.10936068743467331f,
  21 |     0.036000773310661316f,
  22 |     0.0075987582094967365f,
  23 |     0.001028380123898387f
  24 | };
  25 |
  26 | // ------------------------------------------
  27 | // Block and Shared Memory Dimensions
  28 | // ------------------------------------------
  29 | #define BLOCK_X 16
  30 | #define BLOCK_Y 16
  31 | #define HALO    5
  32 |
  33 | #define SHARED_X (BLOCK_X + 2 * HALO)
  34 | #define SHARED_Y (BLOCK_Y + 2 * HALO)
  35 |
  36 | // For partial results after horizontal pass
  37 | #define CONV_X BLOCK_X
  38 | #define CONV_Y SHARED_Y
  39 |
  40 | // ------------------------------------------
  41 | // Utility: Safe pixel fetch w/ zero padding
  42 | // ------------------------------------------
  43 | __device__ __forceinline__ float get_pix_value(
  44 |     const float* img,
  45 |     int b, int c, int y, int x,
  46 |     int CH, int H, int W
  47 | ) {
  48 |     if (x < 0 || x >= W || y < 0 || y >= H) {
  49 |         return 0.0f;
  50 |     }
  51 |     return img[b * CH * H * W + c * H * W + y * W + x];
```

```cuda
  62 | __global__ void fusedssimCUDA(
  63 |     int H,
  64 |     int W,
  65 |     int CH,
  66 |     float C1,
  67 |     float C2,
  68 |     const float* __restrict__ img1,
  69 |     const float* __restrict__ img2,
  70 |     float* __restrict__ ssim_map,
  71 |     float* __restrict__ dm_dmu1,
  72 |     float* __restrict__ dm_dsigma1_sq,
  73 |     float* __restrict__ dm_dsigma12
  74 | ) {
  75 |     auto block = cg::this_thread_block();
  76 |     const int bIdx   = block.group_index().z;  // batch index
  77 |     const int pix_y  = block.group_index().y * BLOCK_Y + block.thread_index().y;
  78 |     const int pix_x  = block.group_index().x * BLOCK_X + block.thread_index().x;
  79 |     const int pix_id = pix_y * W + pix_x;
  80 |     const int num_pix = H * W;
  81 |
  82 |     // Shared memory for the tile (img1, img2)
  83 |     __shared__ float sTile[SHARED_Y][SHARED_X][2];
  84 |     // After horizontal pass, store partial sums here
  85 |     // xconv[y][x] -> (sumX, sumX^2, sumY, sumY^2, sumXY)
  86 |     __shared__ float xconv[CONV_Y][CONV_X][5];
  87 |
  88 |     // Each block processes B x C sub-batches. We loop over channels:
  89 |     for (int c = 0; c < CH; ++c) {
  90 |         // ------------------------------------------------------------
  91 |         // 1) Load (img1, img2) tile + halo into shared memory
  92 |         // ------------------------------------------------------------
  93 |         {
  94 |             const int tileSize = SHARED_Y * SHARED_X;
  95 |             const int threads = BLOCK_X * BLOCK_Y;
  96 |             const int steps = (tileSize + threads - 1) / threads;
  97 |
  98 |             const int tileStartY = block.group_index().y * BLOCK_Y;
  99 |             const int tileStartX = block.group_index().x * BLOCK_X;
 100 |
 101 |             for (int s = 0; s < steps; ++s) {
 102 |                 int tid = s * threads + block.thread_rank();
 103 |                 if (tid < tileSize) {
 104 |                     int local_y = tid / SHARED_X;
 105 |                     int local_x = tid % SHARED_X;
 106 |                     int gy = tileStartY + local_y - HALO;
 107 |                     int gx = tileStartX + local_x - HALO;
 108 |
 109 |                     float X = get_pix_value(img1, bIdx, c, gy, gx, CH, H, W);
 110 |                     float Y = get_pix_value(img2, bIdx, c, gy, gx, CH, H, W);
 111 |
 112 |                     sTile[local_y][local_x][0] = X;
 113 |                     sTile[local_y][local_x][1] = Y;
 114 |                 }
 115 |             }
 116 |         }
 117 |         block.sync();
```

## Separability 和局部统计量

水平 pass 同时计算 `x, x², y, y², xy` 五种部分和并放入 shared memory；垂直 pass 组合局部矩、求 variance/covariance、计算 map。源码没有将五幅完整中间统计图逐次写到 global memory。

```cuda
 120 |         // 2) Horizontal convolution (11x1) in shared memory
 121 |         //    We'll accumulate symmetrical pairs around center.
 122 |         // ------------------------------------------------------------
 123 |         {
 124 |             int ly = threadIdx.y;
 125 |             int lx = threadIdx.x + HALO;  // skip left halo
 126 |
 127 |             float sumX   = 0.f;
 128 |             float sumX2  = 0.f;
 129 |             float sumY   = 0.f;
 130 |             float sumY2  = 0.f;
 131 |             float sumXY  = 0.f;
 132 |
 133 |             // #pragma unroll for those 5 pairs
 134 | #pragma unroll
 135 |             for (int d = 1; d <= HALO; ++d) {
 136 |                 float w = cGauss[HALO - d];
 137 |                 float Xleft  = sTile[ly][lx - d][0];
 138 |                 float Yleft  = sTile[ly][lx - d][1];
 139 |                 float Xright = sTile[ly][lx + d][0];
 140 |                 float Yright = sTile[ly][lx + d][1];
 141 |
 142 |                 sumX  += (Xleft + Xright) * w;
 143 |                 sumX2 += ((Xleft * Xleft) + (Xright * Xright)) * w;
 144 |                 sumY  += (Yleft + Yright) * w;
 145 |                 sumY2 += ((Yleft * Yleft) + (Yright * Yright)) * w;
 146 |                 sumXY += ((Xleft * Yleft) + (Xright * Yright)) * w;
 147 |             }
 148 |             // center
 149 |             {
 150 |                 float centerX = sTile[ly][lx][0];
 151 |                 float centerY = sTile[ly][lx][1];
 152 |                 float wc = cGauss[HALO];
 153 |                 sumX  += centerX * wc;
 154 |                 sumX2 += (centerX * centerX) * wc;
 155 |                 sumY  += centerY * wc;
 156 |                 sumY2 += (centerY * centerY) * wc;
 157 |                 sumXY += (centerX * centerY) * wc;
 158 |             }
 159 |
 160 |             // Write out partial sums
 161 |             xconv[ly][threadIdx.x][0] = sumX;
 162 |             xconv[ly][threadIdx.x][1] = sumX2;
 163 |             xconv[ly][threadIdx.x][2] = sumY;
 164 |             xconv[ly][threadIdx.x][3] = sumY2;
 165 |             xconv[ly][threadIdx.x][4] = sumXY;
 166 |
```

```cuda
 208 |         // ------------------------------------------------------------
 209 |         // 3) Vertical convolution (1x11) + final SSIM
 210 |         // ------------------------------------------------------------
 211 |         {
 212 |             int ly = threadIdx.y + HALO;
 213 |             int lx = threadIdx.x;
 214 |
 215 |             float out0 = 0.f, out1 = 0.f, out2 = 0.f, out3 = 0.f, out4 = 0.f;
 216 |
 217 | #pragma unroll
 218 |             for (int d = 1; d <= HALO; ++d) {
 219 |                 float w = cGauss[HALO - d];
 220 |                 float* top = xconv[ly - d][lx];
 221 |                 float* bot = xconv[ly + d][lx];
 222 |
 223 |                 out0 += (top[0] + bot[0]) * w;
 224 |                 out1 += (top[1] + bot[1]) * w;
 225 |                 out2 += (top[2] + bot[2]) * w;
 226 |                 out3 += (top[3] + bot[3]) * w;
 227 |                 out4 += (top[4] + bot[4]) * w;
 228 |             }
 229 |             // center
 230 |             {
 231 |                 float wC = cGauss[HALO];
 232 |                 float* ctr = xconv[ly][lx];
 233 |                 out0 += ctr[0] * wC;
 234 |                 out1 += ctr[1] * wC;
 235 |                 out2 += ctr[2] * wC;
 236 |                 out3 += ctr[3] * wC;
 237 |                 out4 += ctr[4] * wC;
 238 |             }
 239 |
 240 |             if (pix_x < W && pix_y < H) {
 241 |                 float mu1 = out0;
 242 |                 float mu2 = out2;
 243 |                 float mu1_sq = mu1 * mu1;
 244 |                 float mu2_sq = mu2 * mu2;
 245 |
 246 |                 float sigma1_sq = fmaxf(0.0f, out1 - mu1_sq);
 247 |                 float sigma2_sq = fmaxf(0.0f, out3 - mu2_sq);
 248 |                 float sigma12   = out4 - mu1 * mu2;
 249 |
 250 |                 float A = mu1_sq + mu2_sq + C1;
 251 |                 float B = sigma1_sq + sigma2_sq + C2;
 252 |                 float C_ = 2.f * mu1 * mu2 + C1;
 253 |                 float D_ = 2.f * sigma12 + C2;
 254 |
 255 |                 float val = (C_ * D_) / (A * B);
 256 |                 bool clamped = (val < -1.0f || val > 1.0f);
 257 |                 val = fmaxf(-1.0f, fminf(1.0f, val));
 258 |
 259 |                 int global_idx = bIdx * CH * num_pix + c * num_pix + pix_id;
 260 |                 ssim_map[global_idx] = val;
 261 |
 262 |                 if (dm_dmu1) {
 263 |                     // partial derivatives (zero if clamped)
 264 |                     float d_m_dmu1 = clamped ? 0.0f : (
 265 |                         (mu2 * 2.f * D_) / (A * B)
 266 |                         - (mu2 * 2.f * C_) / (A * B)
 267 |                         - (mu1 * 2.f * C_ * D_) / (A * A * B)
 268 |                         + (mu1 * 2.f * C_ * D_) / (A * B * B)
 269 |                     );
 270 |                     float d_m_dsigma1_sq = clamped ? 0.0f : (-C_ * D_) / (A * B * B);
 271 |                     float d_m_dsigma12   = clamped ? 0.0f : (2.f * C_) / (A * B);
 272 |
 273 |                     dm_dmu1[global_idx]       = d_m_dmu1;
 274 |                     dm_dsigma1_sq[global_idx] = d_m_dsigma1_sq;
 275 |                     dm_dsigma12[global_idx]   = d_m_dsigma12;
 276 |                 }
```

## Backward 和 Python wrapper

Forward 保存三个局部偏导；backward kernel 结合链式梯度并使用 separable Gaussian adjoint。Python API 对 `img1` 返回梯度、对固定 target `img2` 返回 None。

```cuda
 288 | __global__ void fusedssim_backwardCUDA(
 289 |     int H,
 290 |     int W,
 291 |     int CH,
 292 |     float C1,
 293 |     float C2,
 294 |     const float* __restrict__ img1,
 295 |     const float* __restrict__ img2,
 296 |     const float* __restrict__ dL_dmap,
 297 |     float* __restrict__ dL_dimg1,
 298 |     const float* __restrict__ dm_dmu1,
 299 |     const float* __restrict__ dm_dsigma1_sq,
 300 |     const float* __restrict__ dm_dsigma12
 301 | ) {
 302 |     auto block = cg::this_thread_block();
 303 |
 304 |     const int pix_y  = block.group_index().y * BLOCK_Y + block.thread_index().y;
 305 |     const int pix_x  = block.group_index().x * BLOCK_X + block.thread_index().x;
 306 |     const int pix_id = pix_y * W + pix_x;
 307 |     const int num_pix = H * W;
 308 |     const int bIdx   = block.group_index().z;
 309 |
 310 |     // Shared memory for the fused data:
 311 |     // [0]: dm_dmu1*dL, [1]: dm_dsigma1_sq*dL, [2]: dm_dsigma12*dL
 312 |     __shared__ float sData[3][SHARED_Y][SHARED_X];
 313 |     __shared__ float sScratch[CONV_Y][CONV_X][3];
 314 |
 315 |     for (int c = 0; c < CH; ++c) {
 316 |         float p1 = 0.f, p2 = 0.f;
 317 |         if (pix_x < W && pix_y < H) {
 318 |             p1 = get_pix_value(img1, bIdx, c, pix_y, pix_x, CH, H, W);
 319 |             p2 = get_pix_value(img2, bIdx, c, pix_y, pix_x, CH, H, W);
 320 |         }
 321 |
 322 |         // (1) Load + fuse multiplication
 323 |         {
 324 |             const int start_y = block.group_index().y * BLOCK_Y;
 325 |             const int start_x = block.group_index().x * BLOCK_X;
 326 |
 327 |             int tid = threadIdx.y * blockDim.x + threadIdx.x;
 328 |             int warp_id = tid / 32;
 329 |             int lane_id = tid % 32;
 330 |             int totalThreads = BLOCK_X * BLOCK_Y;
```

```python
  19 | class FusedSSIMMap(torch.autograd.Function):
  20 |     @staticmethod
  21 |     def forward(ctx, C1, C2, img1, img2, padding="same", train=True, spatial_dims=2):
  22 |         if spatial_dims == 2:
  23 |             ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = fusedssim(C1, C2, img1, img2, train)
  24 |         elif spatial_dims == 3:
  25 |             ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = fusedssim3d(C1, C2, img1, img2, train)
  26 |
  27 |         if padding == "valid":
  28 |             if spatial_dims == 2:
  29 |                 ssim_map = ssim_map[:, :, 5:-5, 5:-5]
  30 |             elif spatial_dims == 3:
  31 |                 ssim_map = ssim_map[:, :, 5:-5, 5:-5, 5:-5]
  32 |
  33 |         ctx.save_for_backward(img1.detach(), img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
  34 |         ctx.C1 = C1
  35 |         ctx.C2 = C2
  36 |         ctx.padding = padding
  37 |         ctx.spatial_dims = spatial_dims
  38 |
  39 |         return ssim_map
  40 |
  41 |     @staticmethod
  42 |     def backward(ctx, opt_grad):
  43 |         img1, img2, dm_dmu1, dm_dsigma1_sq, dm_dsigma12 = ctx.saved_tensors
  44 |         C1, C2, padding = ctx.C1, ctx.C2, ctx.padding
  45 |         dL_dmap = opt_grad
  46 |         if padding == "valid":
  47 |             dL_dmap = torch.zeros_like(img1)
  48 |             if ctx.spatial_dims == 2:
  49 |                 dL_dmap[:, :, 5:-5, 5:-5] = opt_grad
  50 |             elif ctx.spatial_dims == 3:
  51 |                 dL_dmap[:, :, 5:-5, 5:-5, 5:-5] = opt_grad
  52 |         if ctx.spatial_dims == 2:
  53 |             grad = fusedssim_backward(C1, C2, img1, img2, dL_dmap, dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
  54 |         elif ctx.spatial_dims == 3:
  55 |             grad = fusedssim_backward3d(C1, C2, img1, img2, dL_dmap, dm_dmu1, dm_dsigma1_sq, dm_dsigma12)
  56 |
  57 |         return None, None, grad, None, None, None, None
  58 |
  59 | def fused_ssim3d(img1, img2, padding="same", train=True):
  60 |     if not is_3D_supported:
  61 |         raise RuntimeError("3D fused SSIM is not supported on this device.")
  62 |     C1 = 0.01 ** 2
  63 |     C2 = 0.03 ** 2
  64 |
  65 |     assert padding in allowed_padding
  66 |
  67 |     img1 = img1.contiguous()
  68 |     map = FusedSSIMMap.apply(C1, C2, img1, img2, padding, train, 3)
  69 |     return map.mean()
  70 |
  71 | def fused_ssim(img1, img2, padding="same", train=True):
  72 |     C1 = 0.01 ** 2
  73 |     C2 = 0.03 ** 2
  74 |
  75 |     assert padding in allowed_padding
  76 |
  77 |     img1 = img1.contiguous()
  78 |     map = FusedSSIMMap.apply(C1, C2, img1, img2, padding, train, 2)
  79 |     return map.mean()
```

## 接入和数值说明

训练用 CHW render 的 `unsqueeze(0)` 视图转 NCHW，FP32 `[0,1]`，`padding="same"`，保持原 SSIM scalar mean 和 `L=(1-lambda)*L1+lambda*(1-SSIM)`。完整差异见 `stage3_integration.diff`。两后端的实数公式、window、padding、C1/C2、mean reduction 相同；Fused 上游额外把 variance clamp 到非负且 map clamp 到 [-1,1]，故 FP32 中不承诺 bitwise equality。常数图 forward absolute error `2.262e-4` 保留在 correctness table 中，没有删行或调宽容限。
