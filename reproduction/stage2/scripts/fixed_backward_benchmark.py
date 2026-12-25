#!/usr/bin/env python3
"""Fixed-state 3DGS backward benchmark; one process is one cached mode/threshold."""
import argparse
import csv
import hashlib
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from arguments import ModelParams, PipelineParams, OptimizationParams
from gaussian_renderer import GaussianModel, render
from scene import Scene
from utils.loss_utils import l1_loss, ssim

parser = argparse.ArgumentParser(description=__doc__)
model_group = ModelParams(parser)
pipeline_group = PipelineParams(parser)
optimization_group = OptimizationParams(parser)
parser.add_argument('--scene-name', required=True)
parser.add_argument('--iteration', type=int, default=7000)
parser.add_argument('--rep', type=int, choices=(1, 2, 3), required=True)
parser.add_argument('--view-count', type=int, default=5)
parser.add_argument('--warmup', type=int, default=20)
parser.add_argument('--measure', type=int, default=50)
parser.add_argument('--reference-dir', type=Path, required=True)
parser.add_argument('--latency-csv', type=Path, required=True)
parser.add_argument('--kernel-csv', type=Path, required=True)
parser.add_argument('--gradient-csv', type=Path, required=True)
parser.add_argument('--skip-gradient-validation', action='store_true',
                    help='For independent per-checkpoint timing runs; records validation as NA.')
args = parser.parse_args()

mode = int(os.environ.get('BW_IMPLEMENTATION', '0'))
threshold = int(os.environ.get('BALANCE_THRESHOLD', '8'))
method = {0: 'baseline', 1: 'sw_b', 2: 'sw_s'}.get(mode)
if method is None:
    raise SystemExit(f'Unsupported BW_IMPLEMENTATION={mode}')
if not 0 <= threshold <= 32:
    raise SystemExit(f'Expected threshold in [0,32], got {threshold}')
if args.view_count < 1 or args.warmup < 20 or args.measure < 50:
    raise SystemExit('Use at least one view, 20 warm-up and 50 measured backwards.')

# Keep initialization deterministic; the loaded PLY and camera split are fixed.
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.cuda.set_device(0)

dataset = model_group.extract(args)
pipeline = pipeline_group.extract(args)
opt = optimization_group.extract(args)
gaussians = GaussianModel(dataset.sh_degree)
scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
views = scene.getTestCameras()
if not views:
    raise RuntimeError('No test cameras; run with the same --eval split as training.')
if args.view_count == 1:
    view_indices = [len(views) // 2]
else:
    view_indices = sorted({round(i * (len(views) - 1) / (args.view_count - 1)) for i in range(args.view_count)})
if len(view_indices) != args.view_count:
    raise RuntimeError(f'Could not select {args.view_count} distinct views from {len(views)} cameras')

args.reference_dir.mkdir(parents=True, exist_ok=True)
for path in (args.latency_csv, args.kernel_csv, args.gradient_csv):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        raise FileExistsError(f'Refusing to overwrite existing output: {path}')

background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device='cuda')
model_ply = Path(dataset.model_path) / 'point_cloud' / f'iteration_{args.iteration}' / 'point_cloud.ply'
sha = hashlib.sha256()
with model_ply.open('rb') as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b''):
        sha.update(chunk)
model_sha256 = sha.hexdigest()
params = {
    'xyz': gaussians._xyz,
    'features_dc': gaussians._features_dc,
    'features_rest': gaussians._features_rest,
    'opacity': gaussians._opacity,
    'scaling': gaussians._scaling,
    'rotation': gaussians._rotation,
}

def clear_grads():
    for parameter in params.values():
        parameter.grad = None

def forward_loss(camera):
    image = render(camera, gaussians, pipeline, background)['render']
    target = camera.original_image[:3].cuda()
    l1 = l1_loss(image, target)
    loss = (1.0 - opt.lambda_dssim) * l1 + opt.lambda_dssim * (1.0 - ssim(image, target))
    return loss

def one_backward(camera):
    clear_grads()
    loss = forward_loss(camera)
    loss.backward()
    return loss

def cpu_grads():
    result = {}
    for name, parameter in params.items():
        if parameter.grad is None:
            result[name] = torch.zeros_like(parameter, device='cpu')
        else:
            result[name] = parameter.grad.detach().to(device='cpu', dtype=torch.float32).contiguous()
    return result

def gradient_metrics(actual, reference):
    finite = True
    max_grad = 0.0
    max_abs = 0.0
    abs_sum = 0.0
    sq_error = 0.0
    sq_reference = 0.0
    count = 0
    for name in actual:
        a = actual[name]
        r = reference[name]
        finite = finite and bool(torch.isfinite(a).all().item())
        if a.numel():
            max_grad = max(max_grad, float(a.abs().max().item()))
            d = (a - r).abs()
            max_abs = max(max_abs, float(d.max().item()))
            abs_sum += float(d.double().sum().item())
            sq_error += float((d.double() * d.double()).sum().item())
            sq_reference += float((r.double() * r.double()).sum().item())
            count += a.numel()
    relative_l2 = math.sqrt(sq_error) / math.sqrt(sq_reference) if sq_reference > 0 else 0.0
    return finite, max_grad, max_abs, abs_sum / max(count, 1), relative_l2

def append_rows(path, fieldnames, rows):
    is_new = not path.exists() or not path.stat().st_size
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)

base = {
    'scene': args.scene_name, 'method': method, 'mode': mode,
    'threshold': threshold, 'rep': args.rep,
    'gaussian_count': int(gaussians._xyz.shape[0]),
}
base_fields = ['scene','method','mode','threshold','rep','gaussian_count','model_ply_sha256']
latency_fields = base_fields + ['view_index','view_name','sample','backward_cuda_ms','loss_value']
kernel_fields = base_fields + ['view_index','view_name','kernel_name','kernel_time_us']
gradient_fields = base_fields + ['view_index','view_name','finite','gradient_max_abs','maximum_absolute_error','mean_absolute_error','relative_l2_error','loss_value']
base['model_ply_sha256'] = model_sha256
latency_rows, kernel_rows, gradient_rows = [], [], []

# Populate a deterministic view manifest alongside the first process that runs.
manifest = args.reference_dir.parent / f'{args.scene_name}_threshold_views.csv'
manifest_rows = [{'scene': args.scene_name, 'view_index': i, 'view_name': views[i].image_name,
                  'camera_uid': views[i].uid, 'image_width': views[i].image_width,
                  'image_height': views[i].image_height} for i in view_indices]
if not manifest.exists():
    append_rows(manifest, list(manifest_rows[0]), manifest_rows)

# CUDA timings are collected without an active profiler. Each graph is rebuilt, and
# gradients are cleared before each backward. No optimizer or densification runs.
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
for view_index in view_indices:
    camera = views[view_index]
    warmup_loss = None
    for _ in range(args.warmup):
        loss = one_backward(camera)
        warmup_loss = loss.detach()
    torch.cuda.synchronize()
    target_loss_value = float(warmup_loss.item())

    starts, ends, final_loss_tensor = [], [], None
    for sample in range(1, args.measure + 1):
        clear_grads()
        loss = forward_loss(camera)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        loss.backward()
        end.record()
        starts.append(start)
        ends.append(end)
        final_loss_tensor = loss.detach()
    torch.cuda.synchronize()
    final_loss = float(final_loss_tensor.item())
    if not math.isclose(target_loss_value, final_loss, rel_tol=1e-6, abs_tol=1e-7):
        raise RuntimeError(f'Fixed parameters produced changing loss on view {camera.image_name}: {target_loss_value} vs {final_loss}')
    elapsed_ms = [float(start.elapsed_time(end)) for start, end in zip(starts, ends)]
    for sample, elapsed in enumerate(elapsed_ms, 1):
        latency_rows.append({**base, 'view_index': view_index, 'view_name': camera.image_name,
                             'sample': sample, 'backward_cuda_ms': f'{elapsed:.9f}',
                             'loss_value': f'{final_loss:.9g}'})

    if args.skip_gradient_validation:
        gradient_rows.append({**base, 'view_index': view_index, 'view_name': camera.image_name,
                              'finite': 'NA', 'gradient_max_abs': 'NA',
                              'maximum_absolute_error': 'NA', 'mean_absolute_error': 'NA',
                              'relative_l2_error': 'NA', 'loss_value': f'{final_loss:.9g}'})
    else:
        actual = cpu_grads()
        reference_path = args.reference_dir / f'{args.scene_name}_view_{view_index:02d}_baseline.pt'
        reference_hash_path = reference_path.with_suffix('.sha256')
        if method == 'baseline' and args.rep == 1:
            if reference_path.exists():
                if not reference_hash_path.exists() or reference_hash_path.read_text().strip() != model_sha256:
                    raise RuntimeError(f'Baseline reference state hash mismatch: {reference_path}')
                reference = torch.load(reference_path, map_location='cpu', weights_only=False)
            else:
                reference = actual
                torch.save(reference, reference_path)
                reference_hash_path.write_text(model_sha256 + '\n')
        else:
            if not reference_path.exists():
                raise FileNotFoundError(f'Baseline reference gradients are missing: {reference_path}')
            if not reference_hash_path.exists() or reference_hash_path.read_text().strip() != model_sha256:
                raise RuntimeError(f'Baseline reference state hash mismatch: {reference_path}')
            reference = torch.load(reference_path, map_location='cpu', weights_only=False)
        finite, grad_max, max_abs, mean_abs, rel_l2 = gradient_metrics(actual, reference)
        gradient_rows.append({**base, 'view_index': view_index, 'view_name': camera.image_name,
                              'finite': finite, 'gradient_max_abs': f'{grad_max:.9g}',
                              'maximum_absolute_error': f'{max_abs:.9g}',
                              'mean_absolute_error': f'{mean_abs:.9g}',
                              'relative_l2_error': f'{rel_l2:.9g}',
                              'loss_value': f'{final_loss:.9g}'})

    # Independent, one-pass PyTorch Profiler capture; this does not enter the
    # CUDA Event latency samples above.
    clear_grads()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=False, profile_memory=False, with_stack=False) as prof:
        profile_loss = forward_loss(camera)
        profile_loss.backward()
        torch.cuda.synchronize()
    event_count = 0
    for event in prof.events():
        name = str(getattr(event, 'name', ''))
        if 'renderCUDABW' not in name:
            continue
        device_us = getattr(event, 'self_device_time_total', None)
        if device_us is None:
            device_us = getattr(event, 'device_time_total', None)
        if device_us is None:
            device_us = getattr(event, 'cuda_time_total', 0.0)
        try:
            device_us = float(device_us or 0.0)
        except (TypeError, ValueError):
            continue
        if device_us > 0:
            kernel_rows.append({**base, 'view_index': view_index, 'view_name': camera.image_name,
                                'kernel_name': name, 'kernel_time_us': f'{device_us:.6f}'})
            event_count += 1
    if event_count == 0:
        raise RuntimeError(f'PyTorch Profiler did not capture renderCUDABW for {camera.image_name}')
    print(f"view={view_index} name={camera.image_name} loss={final_loss:.8g} backward_samples={len(elapsed_ms)} kernel_events={event_count}")

if not all(math.isfinite(float(row['backward_cuda_ms'])) for row in latency_rows):
    raise RuntimeError('Non-finite CUDA Event latency')
if not args.skip_gradient_validation and not all(row['finite'] for row in gradient_rows):
    raise RuntimeError('Non-finite model gradient found')

append_rows(args.latency_csv, latency_fields, latency_rows)
append_rows(args.kernel_csv, kernel_fields, kernel_rows)
append_rows(args.gradient_csv, gradient_fields, gradient_rows)
print(f"SUMMARY scene={args.scene_name} method={method} threshold={threshold} rep={args.rep} views={len(view_indices)} gaussians={base['gaussian_count']} peak_allocated_mb={torch.cuda.max_memory_allocated()/1048576:.3f}")
