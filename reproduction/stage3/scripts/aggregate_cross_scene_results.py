#!/usr/bin/env python3
"""CPU-only assembly of Playroom factorial and DrJohnson cross-scene results."""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / 'reproduction/stage3/results'

def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def profiled_kernel(path):
    xs = [float(r['profiler_self_cuda_us']) / 1000.0 for r in rows(path)]
    return statistics.mean(xs), statistics.stdev(xs)

def gaussians(path):
    with path.open('rb') as f:
        for line in f:
            if line.startswith(b'element vertex '):
                return int(line.split()[-1])
    raise ValueError(f'No PLY vertex count: {path}')

def sampled_peak(csv_path):
    values = []
    with csv_path.open(newline='') as f:
        for r in csv.reader(f):
            if len(r) >= 8:
                try:
                    values.append(float(r[5]))
                except ValueError:
                    pass
    return max(values) if values else None

base_kernel, base_kernel_view_sd = profiled_kernel(RESULTS / 'ssim_bottleneck_baseline_fixed_profiler.csv')
swb_kernel, swb_kernel_view_sd = profiled_kernel(RESULTS / 'ssim_bottleneck_audited_profiler.csv')
factorial = {r['group']: r for r in rows(RESULTS / 'factorial_summary.csv')}
factorial_raw = rows(RESULTS / 'factorial_ablation.csv')
base_e2e = float(factorial['A']['training_time_s_mean'])

out = []
for group, name, mode, backend, kernel, kernel_sd in [
    ('A', 'Baseline', 0, 'torch', base_kernel, base_kernel_view_sd),
    ('B', 'ARC-SW-B', 1, 'torch', swb_kernel, swb_kernel_view_sd),
    ('C', 'Fused SSIM', 0, 'fused', base_kernel, base_kernel_view_sd),
    ('D', 'ARC-SW-B + Fused SSIM', 1, 'fused', swb_kernel, swb_kernel_view_sd),
]:
    s = factorial[group]
    out.append({
        'scene':'playroom','method':name,'arc_mode':mode,'ssim_backend':backend,'runs':int(s['runs']),
        'e2e_training_time_mean_s':float(s['training_time_s_mean']),
        'e2e_training_time_sample_sd_s':float(s['training_time_s_sample_sd']),
        'training_loop_time_mean_s':float(s['training_loop_time_s_mean']),
        'cuda_event_iteration_mean_ms':float(s['cuda_event_iteration_mean_ms_mean']),
        'backward_rasterizer_kernel_fixed_mean_ms':kernel,
        'backward_rasterizer_kernel_view_sd_ms':kernel_sd,
        'e2e_speedup_vs_scene_baseline':base_e2e / float(s['training_time_s_mean']),
        'backward_kernel_speedup_vs_scene_baseline':base_kernel / kernel,
        'sampled_peak_vram_mb_mean':float(s['peak_vram_sampled_mb_mean']),
        'final_gaussian_count_mean':float(s['final_gaussian_count_mean']),
        'psnr_mean':float(s['psnr_mean']),'ssim_mean':float(s['ssim_mean']),'lpips_mean':float(s['lpips_mean']),
        'quality_test_views':29,'measurement_scope':'3-run training stats; fixed checkpoint kernel profiler mean across five views',
    })

drj = {}
for method, folder, mode, backend, kernel_file, kernel_mode in [
    ('Baseline','baseline',0,'torch','drjohnson_kernel_baseline_eval_retry_profiler.csv','baseline'),
    ('ARC-SW-B','arc',1,'torch','drjohnson_kernel_sw_b_eval_retry_profiler.csv','swb'),
    ('ARC-SW-B + Fused SSIM','arc_fused',1,'fused','drjohnson_kernel_sw_b_eval_retry_profiler.csv','swb'),
]:
    model = ROOT / 'output/stage3/drjohnson' / folder
    wall = {}
    for line in (ROOT / 'reproduction/stage3/logs' / f'drjohnson_{folder}_wall_time.txt').read_text().splitlines():
        if '=' in line:
            k,v = line.split('=',1); wall[k] = v
    loop = rows(model / 'training_loop_summary.csv')[0]
    metrics = json.loads((model / 'results.json').read_text())['ours_7000']
    profiler_mean, profiler_sd = profiled_kernel(RESULTS / kernel_file)
    gpu_path = ROOT / 'reproduction/stage3/logs' / f'drjohnson_{folder}_nvidia_smi.csv'
    drj[folder] = {
        'scene':'drjohnson','method':method,'arc_mode':mode,'ssim_backend':backend,'runs':1,
        'e2e_training_time_mean_s':float(wall['e2e_training_wall_s']),
        'e2e_training_time_sample_sd_s':'NA','training_loop_time_mean_s':float(loop['training_loop_wall_s']),
        'cuda_event_iteration_mean_ms':float(loop['mean_cuda_event_iteration_ms']),
        'backward_rasterizer_kernel_fixed_mean_ms':profiler_mean,
        'backward_rasterizer_kernel_view_sd_ms':profiler_sd,
        'sampled_peak_vram_mb_mean':sampled_peak(gpu_path),
        'final_gaussian_count_mean':gaussians(model / 'point_cloud/iteration_7000/point_cloud.ply'),
        'psnr_mean':metrics['PSNR'],'ssim_mean':metrics['SSIM'],'lpips_mean':metrics['LPIPS'],
        'quality_test_views':33,
        'measurement_scope':'single training run; fixed ARC checkpoint profiler mean across five test views; training/quality metrics from this method checkpoint',
    }
drj_base = drj['baseline']
for folder in ('baseline','arc','arc_fused'):
    r = drj[folder]
    r['e2e_speedup_vs_scene_baseline'] = drj_base['e2e_training_time_mean_s'] / r['e2e_training_time_mean_s']
    r['backward_kernel_speedup_vs_scene_baseline'] = drj_base['backward_rasterizer_kernel_fixed_mean_ms'] / r['backward_rasterizer_kernel_fixed_mean_ms']
    out.append(r)

path = RESULTS / 'cross_scene_results.csv'
if path.exists():
    raise FileExistsError(f'Refusing to overwrite {path}')
with path.open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader(); w.writerows(out)
for r in out:
    print(r['scene'], r['method'], f"E2E={r['e2e_training_time_mean_s']:.3f}s",
          f"E2E speedup={r['e2e_speedup_vs_scene_baseline']:.3f}x",
          f"fixed kernel={r['backward_rasterizer_kernel_fixed_mean_ms']:.3f}ms",
          f"kernel speedup={r['backward_kernel_speedup_vs_scene_baseline']:.3f}x")
print(f'Wrote {path}')
