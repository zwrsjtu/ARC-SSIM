#!/usr/bin/env python3
"""CUDA-event microbenchmark for original and official Fused SSIM.

Run in three separate processes using distinct --rep and --output values.
Profiler traces are collected in a separate pass and never included in latency
samples. Input tensors are held fixed and only img1 requires gradients.
"""
import argparse
import csv
import statistics
from pathlib import Path
import sys

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.loss_utils import ssim as torch_ssim
from fused_ssim import fused_ssim

# Each tuple is (height, width), matching the NCHW tensor shape below.
SIZES = [(480, 640), (832, 1264), (876, 1332), (1080, 1920)]
parser = argparse.ArgumentParser()
parser.add_argument('--rep', type=int, required=True)
parser.add_argument('--warmup', type=int, default=30)
parser.add_argument('--measure', type=int, default=100)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
if args.rep < 1 or args.warmup < 30 or args.measure < 100:
    raise SystemExit('Use rep>=1, at least 30 warmups, and at least 100 measurements.')
if not torch.cuda.is_available():
    raise SystemExit('CUDA device unavailable')
torch.cuda.set_device(0)
torch.manual_seed(4100 + args.rep)
print(f'rep={args.rep}, gpu={torch.cuda.get_device_name(0)}, torch={torch.__version__}, '
      f'cuda={torch.version.cuda}, warmup={args.warmup}, measure={args.measure}', flush=True)

def score(backend, image, target):
    if backend == 'torch':
        return torch_ssim(image[0], target[0])
    return fused_ssim(image, target, padding='same')

def sample_events(fn):
    for _ in range(args.warmup):
        result = fn()
        del result
    torch.cuda.synchronize()
    starts, ends = [], []
    for _ in range(args.measure):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        starts.append(start); ends.append(end)
        del result
    torch.cuda.synchronize()
    return [float(start.elapsed_time(end)) for start, end in zip(starts, ends)]

def summary(xs):
    return statistics.mean(xs), statistics.median(xs), statistics.stdev(xs), sorted(xs)[int(.95 * (len(xs)-1))]

def one_profile(backend, image, target, needs_backward):
    image.grad = None
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        out = score(backend, image, target)
        if needs_backward:
            out.backward()
    torch.cuda.synchronize()
    cuda_events = []
    for event in prof.events():
        # In the installed PyTorch version CUDA device activities have this enum name.
        if getattr(getattr(event, 'device_type', None), 'name', '') == 'CUDA':
            cuda_events.append(event)
    top = []
    for item in prof.key_averages():
        dev_time = getattr(item, 'self_device_time_total', None)
        if dev_time is None:
            dev_time = getattr(item, 'self_cuda_time_total', 0.0)
        if float(dev_time or 0.0) > 0:
            top.append((item.key, int(item.count), float(dev_time)))
    return len(cuda_events), top, prof

def sample_backward_only(backend, image, target):
    # Build each SSIM graph before recording the start event, so these samples
    # contain the SSIM autograd backward CUDA work only.
    for _ in range(args.warmup):
        image.grad = None
        score(backend, image, target).backward()
    torch.cuda.synchronize()
    starts, ends = [], []
    for _ in range(args.measure):
        image.grad = None
        value = score(backend, image, target)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        value.backward()
        end.record()
        starts.append(start); ends.append(end)
        del value
    torch.cuda.synchronize()
    return [float(start.elapsed_time(end)) for start, end in zip(starts, ends)]

args.output.parent.mkdir(parents=True, exist_ok=True)
sample_path = args.output.with_name(args.output.stem + '_samples.csv')
trace_dir = args.output.parent / f'{args.output.stem}_profiler_traces'
if args.output.exists() or sample_path.exists():
    raise FileExistsError(f'Refusing to overwrite {args.output} or {sample_path}')
trace_dir.mkdir(parents=True, exist_ok=True)
summary_rows, sample_rows, profiler_rows = [], [], []

for height, width in SIZES:
    print(f'benchmarking {width}x{height}', flush=True)
    # Create one deterministic workload per resolution; both implementations
    # receive these same values and upstream scalar gradient.
    target = torch.rand((1, 3, height, width), device='cuda', dtype=torch.float32)
    base = torch.rand_like(target).contiguous()
    for backend in ('torch', 'fused'):
        image = base.detach().requires_grad_(True)
        image4 = image
        def forward():
            return score(backend, image4, target)
        def backward():
            image.grad = None
            value = score(backend, image4, target)
            value.backward()
            return image.grad
        def total():
            image.grad = None
            value = score(backend, image4, target)
            value.backward()
            return value

        torch.cuda.reset_peak_memory_stats()
        measures = {
            'forward': sample_events(forward),
            'backward': sample_backward_only(backend, image4, target),
            'total': sample_events(total),
        }
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        for metric, values in measures.items():
            mean, median, sd, p95 = summary(values)
            summary_rows.append({'rep': args.rep, 'resolution': f'{width}x{height}',
                'width': width, 'height': height, 'backend': backend, 'metric': metric,
                'warmup': args.warmup, 'samples': args.measure, 'mean_ms': f'{mean:.9f}',
                'median_ms': f'{median:.9f}', 'sample_sd_ms': f'{sd:.9f}',
                'p95_ms': f'{p95:.9f}', 'peak_allocated_mb': f'{peak_mb:.3f}'})
            sample_rows.extend({'rep': args.rep, 'resolution': f'{width}x{height}',
                'backend': backend, 'metric': metric, 'sample': index + 1,
                'latency_ms': f'{value:.9f}'} for index, value in enumerate(values))
        print(f'  {backend}: fwd={statistics.mean(measures["forward"]):.3f} ms, '
              f'bwd={statistics.mean(measures["backward"]):.3f} ms, '
              f'total={statistics.mean(measures["total"]):.3f} ms, peak={peak_mb:.1f} MiB', flush=True)

        # Separate one-pass profiler captures for launch/kernel attribution.
        image.grad = None
        fwd_count, fwd_top, fwd_prof = one_profile(backend, image, target, False)
        fwd_prof.export_chrome_trace(str(trace_dir / f'{width}x{height}_{backend}_forward_rep{args.rep}.json'))
        image.grad = None
        total_count, total_top, total_prof = one_profile(backend, image, target, True)
        total_prof.export_chrome_trace(str(trace_dir / f'{width}x{height}_{backend}_forward_backward_rep{args.rep}.json'))
        for scope, entries in [('forward', fwd_top), ('forward_backward', total_top)]:
            count = fwd_count if scope == 'forward' else total_count
            profiler_rows.append({'rep': args.rep, 'resolution': f'{width}x{height}',
                'backend': backend, 'scope': scope, 'cuda_device_event_count': count,
                'event_name': 'TOTAL_CUDA_DEVICE_EVENTS', 'event_count': count,
                'self_device_time_us': ''})
            for key, count, device_us in entries:
                profiler_rows.append({'rep': args.rep, 'resolution': f'{width}x{height}',
                    'backend': backend, 'scope': scope, 'cuda_device_event_count': '',
                    'event_name': key, 'event_count': count,
                    'self_device_time_us': f'{device_us:.6f}'})
    del base, target
    torch.cuda.empty_cache()

with args.output.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
    writer.writeheader(); writer.writerows(summary_rows)
with sample_path.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(sample_rows[0]))
    writer.writeheader(); writer.writerows(sample_rows)
profiler_path = args.output.with_name(args.output.stem + '_profiler.csv')
with profiler_path.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(profiler_rows[0]))
    writer.writeheader(); writer.writerows(profiler_rows)
print(f'wrote {args.output}, {sample_path}, and {profiler_path}', flush=True)
