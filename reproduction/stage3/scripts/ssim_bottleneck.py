#!/usr/bin/env python3
"""Fixed-state component timing for the original 3DGS loss on ARC-SW-B.

One process loads one 7k Playroom checkpoint and five deterministic test views.
CUDA Events measure GPU intervals without per-sample synchronization. A distinct
PyTorch Profiler capture records the rasterizer backward kernel. No optimizer
update is allowed to change the model state: full-iteration timing restores
Gaussian parameters immediately after the event stop on the same CUDA stream.
"""
import argparse
import csv
import os
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from arguments import ModelParams, PipelineParams, OptimizationParams
from gaussian_renderer import GaussianModel, render
from scene import Scene
from utils.loss_utils import l1_loss, ssim


parser = argparse.ArgumentParser()
model_group = ModelParams(parser)
pipeline_group = PipelineParams(parser)
optimization_group = OptimizationParams(parser)
parser.add_argument('--scene-name', default='playroom')
parser.add_argument('--iteration', type=int, default=7000)
parser.add_argument('--view-count', type=int, default=5)
parser.add_argument('--warmup', type=int, default=20)
parser.add_argument('--measure', type=int, default=50)
parser.add_argument('--ssim-backend', choices=['torch', 'fused'], default='torch')
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()

if args.view_count < 5 or args.warmup < 20 or args.measure < 50:
    raise SystemExit('Requires at least 5 views, 20 warm-up and 50 measured iterations.')
if not torch.cuda.is_available():
    raise SystemExit('CUDA device unavailable')
torch.cuda.set_device(0)
torch.manual_seed(0); np.random.seed(0); random.seed(0)
mode = os.environ.get('BW_IMPLEMENTATION', 'unset')
threshold = os.environ.get('BALANCE_THRESHOLD', 'unset')
if args.ssim_backend == 'fused':
    from fused_ssim import fused_ssim
    def selected_ssim(image, target):
        return fused_ssim(image.unsqueeze(0), target.unsqueeze(0), padding='same')
else:
    def selected_ssim(image, target):
        return ssim(image, target)
method_name = ('baseline' if mode == '0' else 'sw_b' if mode == '1' else f'mode_{mode}') + f'_{args.ssim_backend}_ssim'
print(f'ARC mode={mode}; SSIM backend={args.ssim_backend}; threshold={threshold}; '
      f'GPU={torch.cuda.get_device_name(0)}; torch={torch.__version__}; '
      f'torch CUDA={torch.version.cuda}; device capability={torch.cuda.get_device_capability(0)}', flush=True)

dataset = model_group.extract(args)
pipe = pipeline_group.extract(args)
opt = optimization_group.extract(args)
gaussians = GaussianModel(dataset.sh_degree)
scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
views = scene.getTestCameras()
indices = sorted({round(i * (len(views)-1) / (args.view_count-1)) for i in range(args.view_count)})
if len(indices) != args.view_count:
    raise RuntimeError('Cannot select distinct test views')
background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0],
                          dtype=torch.float32, device='cuda')
params = [gaussians._xyz, gaussians._features_dc, gaussians._features_rest,
          gaussians._opacity, gaussians._scaling, gaussians._rotation]

def clear_grads():
    for p in params:
        p.grad = None

def render_view(camera):
    return render(camera, gaussians, pipe, background)['render']

def event_samples(fn, warmup, count):
    for _ in range(warmup):
        value = fn()
        del value
    torch.cuda.synchronize()
    starts, ends = [], []
    for _ in range(count):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        value = fn()
        end.record()
        starts.append(start); ends.append(end)
        del value
    torch.cuda.synchronize()
    return [float(s.elapsed_time(e)) for s, e in zip(starts, ends)]

def backward_only_samples(make_backward, warmup, count):
    """Time only an autograd backward after building its graph off interval."""
    for _ in range(warmup):
        make_backward()()
    torch.cuda.synchronize()
    starts, ends = [], []
    for _ in range(count):
        backward = make_backward()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        backward()
        end.record()
        starts.append(start); ends.append(end)
        del backward
    torch.cuda.synchronize()
    return [float(s.elapsed_time(e)) for s, e in zip(starts, ends)]

def summarize(xs):
    return statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0

rows = []
kernel_rows = []
args.output.parent.mkdir(parents=True, exist_ok=True)
if args.output.exists() and args.output.stat().st_size:
    raise FileExistsError(f'Refusing to overwrite {args.output}')

for view_index in indices:
    camera = views[view_index]
    target = camera.original_image[:3].cuda()

    raster_fwd = event_samples(lambda: render_view(camera), args.warmup, args.measure)
    # A fixed detached render keeps L1/SSIM microtimings independent from Rasterizer.
    with torch.no_grad():
        fixed_image = render_view(camera).detach()
    l1_fwd = event_samples(lambda: l1_loss(fixed_image, target), args.warmup, args.measure)
    ssim_fwd = event_samples(lambda: selected_ssim(fixed_image, target), args.warmup, args.measure)

    def make_ssim_backward():
        x = fixed_image.detach().requires_grad_(True)
        score = selected_ssim(x, target)
        return lambda: score.backward()
    ssim_bwd = backward_only_samples(make_ssim_backward, args.warmup, args.measure)

    def make_full_loss_backward():
        clear_grads()
        image = render_view(camera)
        loss = (1.0-opt.lambda_dssim)*l1_loss(image, target) + opt.lambda_dssim*(1.0-selected_ssim(image, target))
        return lambda: loss.backward()
    full_backward = backward_only_samples(make_full_loss_backward, args.warmup, args.measure)

    # Isolate Rasterizer autograd using a fixed upstream image gradient.
    with torch.no_grad():
        image_shape = render_view(camera).shape
    upstream = torch.ones(image_shape, dtype=torch.float32, device='cuda')
    def make_raster_backward():
        clear_grads()
        image = render_view(camera)
        return lambda: image.backward(upstream)
    raster_bwd = backward_only_samples(make_raster_backward, args.warmup, args.measure)

    # Profiler is a separate, single-capture run and its timing is not mixed into Event data.
    clear_grads()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        image = render_view(camera)
        loss = (1.0-opt.lambda_dssim)*l1_loss(image, target) + opt.lambda_dssim*(1.0-selected_ssim(image, target))
        loss.backward()
    torch.cuda.synchronize()
    matches = []
    for item in prof.key_averages():
        if 'renderCUDABW_butterfly' in item.key or 'renderCUDABW_original' in item.key:
            cuda_us = getattr(item, 'self_cuda_time_total', None)
            if cuda_us is None:
                cuda_us = getattr(item, 'self_device_time_total', 0.0)
            matches.append((item.key, float(cuda_us)))
    if not matches:
        matches = [(item.key, float(getattr(item, 'self_cuda_time_total', 0.0)))
                   for item in prof.key_averages() if 'renderCUDABW' in item.key]
    for key, us in matches:
        kernel_rows.append({'scene': args.scene_name, 'view_index': view_index,
                            'view_name': camera.image_name, 'kernel_name': key,
                            'profiler_self_cuda_us': us})

    # Optimizer timing with fixed Gaussian parameters. CUDA state is cloned once,
    # optimizer state is warmed, and parameter restoration occurs after each stop event.
    gaussians.training_setup(opt)
    gaussians.update_learning_rate(args.iteration - 1)
    snapshots = [p.detach().clone() for p in params]
    for p in params:
        p.grad = torch.ones_like(p)
    for _ in range(args.warmup):
        gaussians.optimizer.step()
        for p, saved in zip(params, snapshots): p.data.copy_(saved)
    torch.cuda.synchronize()
    starts, ends = [], []
    for _ in range(args.measure):
        start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
        start.record(); gaussians.optimizer.step(); end.record()
        starts.append(start); ends.append(end)
        for p, saved in zip(params, snapshots): p.data.copy_(saved)
    torch.cuda.synchronize()
    optim = [float(s.elapsed_time(e)) for s,e in zip(starts,ends)]
    clear_grads()

    # One training-like step: forward render + original loss + full autograd + optimizer.
    # Densification, validation, saving and Python synchronization are excluded.
    def full_iteration():
        clear_grads()
        image = render_view(camera)
        l1 = l1_loss(image, target)
        score = selected_ssim(image, target)
        loss = (1.0-opt.lambda_dssim)*l1 + opt.lambda_dssim*(1.0-score)
        loss.backward()
        gaussians.optimizer.step()
        return loss
    for _ in range(args.warmup):
        z = full_iteration(); del z
        for p,saved in zip(params,snapshots): p.data.copy_(saved)
    torch.cuda.synchronize()
    starts, ends = [], []
    for _ in range(args.measure):
        start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
        start.record(); value = full_iteration(); end.record()
        starts.append(start); ends.append(end); del value
        for p,saved in zip(params,snapshots): p.data.copy_(saved)
    torch.cuda.synchronize()
    full = [float(s.elapsed_time(e)) for s,e in zip(starts,ends)]

    # Report means and within-process sample SD; raw samples are stored in a side CSV.
    metric_samples = {
        'forward_rasterization': raster_fwd, 'l1_forward': l1_fwd,
        f'{args.ssim_backend}_ssim_forward': ssim_fwd, f'{args.ssim_backend}_ssim_backward': ssim_bwd,
        'full_loss_backward_only': full_backward,
        'backward_rasterizer_event_upstream_ones': raster_bwd,
        'optimizer_step': optim, 'full_iteration_no_densification_eval_save': full,
    }
    for metric, xs in metric_samples.items():
        mu, sd = summarize(xs)
        rows.append({'scene': args.scene_name, 'method': method_name,
                     'view_index': view_index, 'view_name': camera.image_name,
                     'metric': metric, 'samples': len(xs), 'mean_ms': f'{mu:.9f}',
                     'sample_sd_within_process_ms': f'{sd:.9f}'})
        raw_path = args.output.with_name(args.output.stem + '_raw.csv')
        with raw_path.open('a', newline='') as f:
            writer = csv.writer(f)
            if f.tell() == 0: writer.writerow(['scene','view_index','view_name','metric','sample','latency_ms'])
            writer.writerows([[args.scene_name, view_index, camera.image_name, metric, i+1, f'{x:.9f}'] for i,x in enumerate(xs)])
    print(f'view={view_index} {camera.image_name}: '
          f'render={statistics.mean(raster_fwd):.3f} ms, '
          f'SSIM fwd={statistics.mean(ssim_fwd):.3f} ms, '
          f'SSIM bwd={statistics.mean(ssim_bwd):.3f} ms, '
          f'raster bwd event={statistics.mean(raster_bwd):.3f} ms, '
          f'full iteration={statistics.mean(full):.3f} ms', flush=True)

with args.output.open('w', newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)
kernel_path=args.output.with_name(args.output.stem + '_profiler.csv')
with kernel_path.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['scene','view_index','view_name','kernel_name','profiler_self_cuda_us'])
    writer.writeheader(); writer.writerows(kernel_rows)
print(f'Wrote Event samples: {args.output}; profiler kernels: {kernel_path}', flush=True)
