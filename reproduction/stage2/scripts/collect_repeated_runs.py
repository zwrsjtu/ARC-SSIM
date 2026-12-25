#!/usr/bin/env python3
"""Collect the preserved Playroom r1 outputs and stage-two r2/r3 outputs."""
import argparse
import csv
import math
import re
from pathlib import Path
from statistics import mean, stdev

METHODS = {'baseline': 0, 'sw_b': 1, 'sw_s': 2}
MODE_MARKERS = {
    'baseline': 'BW IMPLEMENTATION: ORIGINAL (no optimization)',
    'sw_b': 'BW IMPLEMENTATION: BUTTERFLY (SW-B)',
    'sw_s': 'BW IMPLEMENTATION: SERIALIZED (SW-S)',
}
FIELDS = [
    'scene','method','mode','threshold','run_id','seed','iterations','resolution','data_device',
    'training_time_s','training_loop_time_s','iteration_time_cuda_event_ms_mean',
    'iteration_time_cuda_event_ms_sd_within_run','iterations_per_second_loop','iterations_per_second_e2e',
    'peak_gpu_memory_mb','gpu_utilization_mean_pct','gpu_temperature_mean_c','gpu_power_mean_w',
    'gpu_clock_mean_mhz','gpu_temperature_before_c','gpu_power_before_w','gpu_clock_before_mhz',
    'gpu_memory_before_mb','gpu_processes_before','gaussian_count','final_training_loss','test_views',
    'PSNR','SSIM','LPIPS','PSNR_test_view_sd','SSIM_test_view_sd','LPIPS_test_view_sd',
    'train_log','command_record','gpu_samples','gpu_snapshot_before','gpu_snapshot_after'
]


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def parse_elapsed(path, iterations=7000):
    if not path.exists():
        return None
    text = path.read_text(errors='replace')
    hits = re.findall(rf'{iterations}/{iterations} \[([0-9:]+)<', text)
    if not hits:
        return None
    seconds = 0
    for part in hits[-1].split(':'):
        seconds = 60 * seconds + int(part)
    return float(seconds)


def ply_count(path):
    if not path.exists():
        return None
    with path.open('rb') as f:
        for line in f:
            line = line.decode('ascii', 'replace').strip()
            if line.startswith('element vertex '):
                return int(line.split()[-1])
            if line == 'end_header':
                break
    return None


def event_summary(model):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        acc = EventAccumulator(str(model), size_guidance={'scalars': 0})
        acc.Reload()
        tags = acc.Tags().get('scalars', [])
        times = [x.value for x in acc.Scalars('iter_time')] if 'iter_time' in tags else []
        losses = [x.value for x in acc.Scalars('train_loss_patches/total_loss')] if 'train_loss_patches/total_loss' in tags else []
        return (mean(times) if times else None, stdev(times) if len(times)>1 else None,
                losses[-1] if losses else None)
    except Exception:
        return None, None, None


def gpu_sample_summary(path):
    util, memory, temp, power, clock = [], [], [], [], []
    if not path.exists():
        return None, None, None, None, None
    for raw in path.read_text(errors='replace').splitlines():
        parts = [p.strip() for p in raw.split(',')]
        try:
            if len(parts) >= 8:
                # timestamp,temp,power,graphics clock,memory clock,used,total,util
                temp.append(float(parts[1])); power.append(float(parts[2])); clock.append(float(parts[3]))
                memory.append(float(parts[5])); util.append(float(parts[7]))
            elif len(parts) >= 2:
                util.append(float(parts[0])); memory.append(float(parts[1]))
        except ValueError:
            continue
    return (max(memory) if memory else None,
            mean(util) if util else None,
            mean(temp) if temp else None,
            mean(power) if power else None,
            mean(clock) if clock else None)


def snapshot_metrics(path):
    result = {'temp': None, 'power': None, 'clock': None, 'memory': None, 'processes': 'NA'}
    if not path.exists():
        return result
    text = path.read_text(errors='replace')
    for line in text.splitlines():
        if line.startswith('index, name, temperature.gpu'):
            continue
        if 'NVIDIA GeForce' in line and 'MiB' in line and ',' in line:
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 10:
                try:
                    result['temp'] = float(parts[2].split()[0])
                    result['power'] = float(parts[3].split()[0])
                    result['clock'] = float(parts[5].split()[0])
                    result['memory'] = float(parts[7].split()[0])
                except ValueError:
                    pass
    marker = '--- compute processes ---'
    if marker in text:
        block = text.split(marker, 1)[1].split('--- full nvidia-smi ---', 1)[0].strip()
        result['processes'] = block if block else 'none'
    return result


def per_view_stats(path):
    output = {'PSNR': None, 'SSIM': None, 'LPIPS': None,
              'PSNR_sd': None, 'SSIM_sd': None, 'LPIPS_sd': None, 'views': 0}
    if not path.exists():
        return output
    import json
    data = json.loads(path.read_text())
    block = data.get('ours_7000', data.get('test', {}).get('ours_7000', {}))
    if block:
        for k in ('PSNR','SSIM','LPIPS'):
            try:
                output[k] = float(block[k])
            except (KeyError, TypeError, ValueError):
                pass
    view_path = path.with_name('per_view.json')
    if view_path.exists():
        per = json.loads(view_path.read_text())
        per_method = per.get('ours_7000', per.get('test', {}).get('ours_7000', {}))
        for k in ('PSNR','SSIM','LPIPS'):
            values = per_method.get(k, {})
            nums = [float(v) for v in values.values()]
            output[k + '_sd'] = stdev(nums) if len(nums)>1 else None
            if output[k] is None and nums:
                output[k] = mean(nums)
            if k == 'PSNR':
                output['views'] = len(nums)
    return output


def f(value, digits=9):
    if value is None or not math.isfinite(float(value)):
        return 'NA'
    return f'{float(value):.{digits}f}'


def build_run(root, method, run_id):
    mode = METHODS[method]
    if run_id == 'r1':
        model = root / 'output/playroom' / method
        log = root / 'reproduction/logs' / f'train_{method}.log'
        wall_path = root / 'reproduction/logs' / f'wall_{method}.txt'
        gpu_path = root / 'reproduction/logs' / f'gpu_{method}.csv'
        command_path = root / 'reproduction/scripts/run_benchmark.sh'
        before_path = after_path = Path('/nonexistent')
        meta = {}
        meta_path = model / 'reproduction_run.txt'
        if meta_path.exists():
            for line in meta_path.read_text().splitlines():
                if '=' in line:
                    k,v=line.split('=',1); meta[k]=v
    else:
        model = root / 'output/playroom/stage2/repeats' / run_id / method
        logroot = root / 'reproduction/stage2/logs/repeats'
        stem = f'{run_id}_{method}'
        log = logroot / f'train_{stem}.log'
        wall_path = logroot / f'wall_{stem}.txt'
        gpu_path = logroot / f'gpu_{stem}.csv'
        command_path = logroot / f'command_{stem}.txt'
        before_path = logroot / f'before_{stem}.txt'
        after_path = logroot / f'after_{stem}.txt'
        meta = {}
        meta_path = model / 'reproduction_run.txt'
        if meta_path.exists():
            for line in meta_path.read_text().splitlines():
                if '=' in line:
                    k,v=line.split('=',1); meta[k]=v
    point_cloud = model / 'point_cloud/iteration_7000/point_cloud.ply'
    try:
        wall = float(wall_path.read_text().strip().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        wall = None
    loop = parse_elapsed(log)
    event_mean, event_sd, loss = event_summary(model)
    memory_peak, util_mean, temp_mean, power_mean, clock_mean = gpu_sample_summary(gpu_path)
    if run_id == 'r1':
        try:
            qrow = next(r for r in read_csv(root/'reproduction/results/quality_metrics.csv') if r['method']==method)
            quality = {'PSNR': float(qrow['PSNR']), 'SSIM': float(qrow['SSIM']), 'LPIPS': float(qrow['LPIPS'])}
            quality_views = per_view_stats(model/'results.json')
        except Exception:
            quality = {}; quality_views = {}
        try:
            b = next(r for r in read_csv(root/'reproduction/results/benchmark.csv') if r['method']==method)
            memory_peak = float(b['peak_vram_mb'])
            util_mean = float(b['gpu_utilization_pct'])
            event_mean = float(b['mean_iter_cuda_event_ms'])
            loss = float(b['final_training_loss'])
        except Exception:
            pass
    else:
        quality_views = per_view_stats(model/'results.json')
        quality = {k: quality_views.get(k) for k in ('PSNR','SSIM','LPIPS')}
    if event_mean is None:
        event_mean = 0.0
    if event_sd is None:
        event_sd = None
    before = snapshot_metrics(before_path)
    after = snapshot_metrics(after_path)
    count = ply_count(point_cloud)
    rows = {
        'scene':'playroom', 'method':method, 'mode':mode, 'threshold':8,
        'run_id':run_id, 'seed':0, 'iterations':7000, 'resolution':'1264x832',
        'data_device':'cpu', 'training_time_s':f(wall), 'training_loop_time_s':f(loop,3),
        'iteration_time_cuda_event_ms_mean':f(event_mean),
        'iteration_time_cuda_event_ms_sd_within_run':f(event_sd),
        'iterations_per_second_loop':f(7000/loop if loop else None),
        'iterations_per_second_e2e':f(7000/wall if wall else None),
        'peak_gpu_memory_mb':f(memory_peak), 'gpu_utilization_mean_pct':f(util_mean),
        'gpu_temperature_mean_c':f(temp_mean), 'gpu_power_mean_w':f(power_mean),
        'gpu_clock_mean_mhz':f(clock_mean), 'gpu_temperature_before_c':f(before['temp']),
        'gpu_power_before_w':f(before['power']), 'gpu_clock_before_mhz':f(before['clock']),
        'gpu_memory_before_mb':f(before['memory']), 'gpu_processes_before':before['processes'],
        'gaussian_count':count if count is not None else 'NA', 'final_training_loss':f(loss),
        'test_views':quality_views.get('views','NA'),
        'PSNR':f(quality.get('PSNR')), 'SSIM':f(quality.get('SSIM')), 'LPIPS':f(quality.get('LPIPS')),
        'PSNR_test_view_sd':f(quality_views.get('PSNR_sd')), 'SSIM_test_view_sd':f(quality_views.get('SSIM_sd')),
        'LPIPS_test_view_sd':f(quality_views.get('LPIPS_sd')),
        'train_log':str(log), 'command_record':str(command_path), 'gpu_samples':str(gpu_path),
        'gpu_snapshot_before':str(before_path), 'gpu_snapshot_after':str(after_path),
    }
    if not point_cloud.exists() or wall is None or loop is None or count is None:
        raise RuntimeError(f'Incomplete run {run_id}/{method}: model, wall, loop, or PLY count missing')
    if not log.exists() or MODE_MARKERS[method] not in log.read_text(errors='replace'):
        raise RuntimeError(f'Mode was not verified in stdout for {run_id}/{method}')
    if f'BALANCE_THRESHOLD: 8' not in log.read_text(errors='replace'):
        raise RuntimeError(f'Threshold not verified in stdout for {run_id}/{method}')
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    args=ap.parse_args()
    root=args.root.resolve()
    rows=[]
    for run_id in ('r1','r2','r3'):
        for method in METHODS:
            rows.append(build_run(root,method,run_id))
    out=root/'reproduction/stage2/results/repeated_runs.csv'
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as fobj:
        w=csv.DictWriter(fobj,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    # Mean and sample SD are across three independent run-level values. Test-view
    # SD and within-run iteration SD remain separate fields in repeated_runs.csv.
    metric_specs=[
        ('training_time_s','s'),('training_loop_time_s','s'),
        ('iteration_time_cuda_event_ms_mean','ms'),('iterations_per_second_loop','iter/s'),
        ('iterations_per_second_e2e','iter/s'),('peak_gpu_memory_mb','MiB'),
        ('gpu_utilization_mean_pct','%'),('PSNR','dB'),('SSIM',''),('LPIPS',''),
        ('gaussian_count','count'),('final_training_loss',''),
    ]
    summaries=[]
    for method in METHODS:
        group=[r for r in rows if r['method']==method]
        for metric,unit in metric_specs:
            vals=[]
            for r in group:
                try: vals.append(float(r[metric]))
                except (ValueError,TypeError): pass
            summaries.append({'method':method,'metric':metric,'n_runs':len(vals),
                              'mean':f(mean(vals) if vals else None),
                              'sample_sd_between_runs':f(stdev(vals) if len(vals)>1 else None),
                              'unit':unit,'scope':'between independent training runs'})
    # Speedups use ratios of method means, never mean of individually rounded ratios.
    base={m:mean([float(r['training_time_s']) for r in rows if r['method']==m]) for m in METHODS}
    loop={m:mean([float(r['training_loop_time_s']) for r in rows if r['method']==m]) for m in METHODS}
    events={m:mean([float(r['iteration_time_cuda_event_ms_mean']) for r in rows if r['method']==m]) for m in METHODS}
    for method in METHODS:
        for metric, values in [('end_to_end_speedup_vs_baseline',base),
                               ('training_loop_speedup_vs_baseline',loop),
                               ('cuda_event_interval_speedup_vs_baseline',events)]:
            summaries.append({'method':method,'metric':metric,'n_runs':3,
                              'mean':f(values['baseline']/values[method]),
                              'sample_sd_between_runs':'NA','unit':'×',
                              'scope':'ratio of method mean to baseline mean'})
    summary_path=out.with_name('repeated_runs_summary.csv')
    with summary_path.open('w',newline='') as fobj:
        w=csv.DictWriter(fobj,fieldnames=['method','metric','n_runs','mean','sample_sd_between_runs','unit','scope'])
        w.writeheader(); w.writerows(summaries)
    print(f'Wrote {len(rows)} run rows: {out}')
    print(f'Wrote {len(summaries)} summary rows: {summary_path}')

if __name__=='__main__': main()
