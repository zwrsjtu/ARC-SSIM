#!/usr/bin/env python3
"""Aggregate Stage 3 factorial runs using CPU-only file parsing."""
import csv
import json
import math
import statistics
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / 'reproduction/stage3/results'
RUNS = {
    'A': ('baseline', 0, 'torch'),
    'B': ('arc_sw_b', 1, 'torch'),
    'C': ('fused_ssim', 0, 'fused'),
    'D': ('arc_sw_b_fused', 1, 'fused'),
}
RUN_IDS = [1, 2, 3]

def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def read_ply_vertices(path):
    with path.open('rb') as f:
        for line in f:
            text = line.decode('ascii', errors='ignore').strip()
            if text.startswith('element vertex '):
                return int(text.split()[-1])
            if text == 'end_header':
                break
    raise ValueError(f'No vertex count in {path}')

def read_gpu_samples(path):
    samples=[]
    with path.open(newline='') as f:
        for row in csv.reader(f):
            if len(row) < 8:
                continue
            try:
                samples.append({'temperature_c':float(row[1]), 'power_w':float(row[2]),
                    'memory_used_mb':float(row[5]), 'memory_total_mb':float(row[6]),
                    'utilization_pct':float(row[7])})
            except ValueError:
                continue
    if not samples:
        raise ValueError(f'No parsed GPU samples in {path}')
    return samples

def read_training_loss(model):
    acc=EventAccumulator(str(model), size_guidance={'scalars':0})
    acc.Reload()
    vals=acc.Scalars('train_loss_patches/total_loss')
    if not vals or vals[-1].step != 7000:
        raise ValueError(f'Missing final loss at step 7000 in {model}')
    return float(vals[-1].value)

def read_timing_samples(path):
    rows=read_csv(path)
    return [float(r['cuda_event_render_loss_backward_ms']) for r in rows]

# Fixed-input SSIM measurements: three separate benchmark processes, same
# 1264x832 workload, 100 events/process, 30 warm-ups.
micro = read_csv(RESULTS / 'ssim_microbenchmark.csv')
micro_by = {(r['resolution'], r['metric']):r for r in micro}
fixed_ssim={}
for backend in ('torch','fused'):
    fixed_ssim[backend]={m:micro_by[('1264x832',m)] for m in ('forward','backward','total')}

# Fixed checkpoint target CUDA kernel self-time, one profiler capture per view.
def mean_sd_kernel(path):
    rows=read_csv(path)
    values=[float(r['profiler_self_cuda_us'])/1000 for r in rows if r.get('kernel_name')]
    return statistics.mean(values), statistics.stdev(values)
base_kernel_mean,base_kernel_sd=mean_sd_kernel(RESULTS/'ssim_bottleneck_baseline_fixed_profiler.csv')
swb_kernel_mean,swb_kernel_sd=mean_sd_kernel(RESULTS/'ssim_bottleneck_audited_profiler.csv')

raw=[]
for group,(method,arc_mode,backend) in RUNS.items():
    for run_id in RUN_IDS:
        run=f'{group}_run{run_id}'
        model=ROOT/'output/stage3/factorial'/run
        timing=read_csv(model/'training_loop_summary.csv')[0]
        events=read_timing_samples(model/'training_timing.csv')
        gpu=read_gpu_samples(ROOT/'reproduction/stage3/logs'/f'factorial_{run}_nvidia_smi.csv')
        wall_rows=read_csv(ROOT/'reproduction/stage3/logs'/f'factorial_{run}_wall_time.txt') if False else None
        wall_path=ROOT/'reproduction/stage3/logs'/f'factorial_{run}_wall_time.txt'
        wall={}
        for line in wall_path.read_text().splitlines():
            if '=' in line:
                k,v=line.split('=',1); wall[k]=v
        metrics=json.loads((model/'results.json').read_text())['ours_7000']
        ply=model/'point_cloud/iteration_7000/point_cloud.ply'
        ssimrow=fixed_ssim[backend]
        raw.append({
            'group':group,'method':method,'arc_mode':arc_mode,'ssim_backend':backend,
            'run_id':run_id,'scene':'playroom','gpu':'NVIDIA RTX 3080 Ti',
            'threshold':8,'iterations':7000,'resolution':'1264x832','quality_views':29,
            'training_time_s':float(wall['e2e_training_wall_s']),
            'training_loop_time_s':float(timing['training_loop_wall_s']),
            'cuda_event_iteration_mean_ms':statistics.mean(events),
            'cuda_event_iteration_sd_within_run_ms':statistics.stdev(events),
            'e2e_iterations_per_s':7000/float(wall['e2e_training_wall_s']),
            'loop_iterations_per_s':7000/float(timing['training_loop_wall_s']),
            'ssim_forward_fixed_ms':float(ssimrow['forward']['torch_mean_ms' if backend=='torch' else 'fused_mean_ms']),
            'ssim_backward_fixed_ms':float(ssimrow['backward']['torch_mean_ms' if backend=='torch' else 'fused_mean_ms']),
            'ssim_total_fixed_ms':float(ssimrow['total']['torch_mean_ms' if backend=='torch' else 'fused_mean_ms']),
            'ssim_process_sd_fixed_ms':float(ssimrow['total']['torch_between_process_sd_ms' if backend=='torch' else 'fused_between_process_sd_ms']),
            'backward_rasterizer_kernel_fixed_ms':base_kernel_mean if arc_mode==0 else swb_kernel_mean,
            'backward_rasterizer_kernel_view_sd_ms':base_kernel_sd if arc_mode==0 else swb_kernel_sd,
            'peak_vram_sampled_mb':max(x['memory_used_mb'] for x in gpu),
            'gpu_utilization_mean_pct':statistics.mean(x['utilization_pct'] for x in gpu),
            'gpu_utilization_peak_pct':max(x['utilization_pct'] for x in gpu),
            'gpu_temperature_peak_c':max(x['temperature_c'] for x in gpu),
            'final_gaussian_count':read_ply_vertices(ply),
            'final_training_loss':read_training_loss(model),
            'psnr':float(metrics['PSNR']),'ssim':float(metrics['SSIM']),'lpips':float(metrics['LPIPS']),
            'model_path':str(model.relative_to(ROOT)),
            'gpu_samples_path':str((ROOT/'reproduction/stage3/logs'/f'factorial_{run}_nvidia_smi.csv').relative_to(ROOT)),
        })

raw_path=RESULTS/'factorial_ablation.csv'
if raw_path.exists(): raise FileExistsError(raw_path)
with raw_path.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(raw[0])); writer.writeheader(); writer.writerows(raw)

metrics_to_summarize=['training_time_s','training_loop_time_s','cuda_event_iteration_mean_ms',
    'e2e_iterations_per_s','loop_iterations_per_s','peak_vram_sampled_mb','gpu_utilization_mean_pct',
    'gpu_utilization_peak_pct','gpu_temperature_peak_c','final_gaussian_count','final_training_loss',
    'psnr','ssim','lpips']
summaries=[]
for group,(method,arc_mode,backend) in RUNS.items():
    g=[r for r in raw if r['group']==group]
    row={'group':group,'method':method,'arc_mode':arc_mode,'ssim_backend':backend,'runs':len(g)}
    for key in metrics_to_summarize:
        vals=[float(r[key]) for r in g]
        row[key+'_mean']=statistics.mean(vals)
        row[key+'_sample_sd']=statistics.stdev(vals)
    summaries.append(row)
summary_path=RESULTS/'factorial_summary.csv'
if summary_path.exists(): raise FileExistsError(summary_path)
with summary_path.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)

by_group={r['group']:r for r in summaries}
ta,tb,tc,td=[by_group[g]['training_time_s_mean'] for g in 'ABCD']
sample_sd={g:by_group[g]['training_time_s_sample_sd'] for g in 'ABCD'}
interaction=td-tb-tc+ta
interaction_se=math.sqrt(sum(sample_sd[g]**2/3 for g in 'ABCD'))
block_interactions=[]
for run_id in RUN_IDS:
    t={r['group']:r['training_time_s'] for r in raw if r['run_id']==run_id}
    block_interactions.append(t['D']-t['B']-t['C']+t['A'])
inter_path=RESULTS/'interaction_analysis.csv'
with inter_path.open('w',newline='') as f:
    fields=['scope','T_A_s','T_B_s','T_C_s','T_D_s','T_D_expected_s','interaction_s','interaction_independent_se_s',
            'block_interaction_sample_sd_s','arc_speedup_vs_A','fused_speedup_vs_A','combined_speedup_vs_A',
            'incremental_speedup_D_vs_B','additional_time_reduction_vs_B']
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
    w.writerow({'scope':'E2E training means over 3 independent runs',
        'T_A_s':ta,'T_B_s':tb,'T_C_s':tc,'T_D_s':td,'T_D_expected_s':tb+tc-ta,
        'interaction_s':interaction,'interaction_independent_se_s':interaction_se,
        'block_interaction_sample_sd_s':statistics.stdev(block_interactions),
        'arc_speedup_vs_A':ta/tb,'fused_speedup_vs_A':ta/tc,'combined_speedup_vs_A':ta/td,
        'incremental_speedup_D_vs_B':tb/td,'additional_time_reduction_vs_B':(tb-td)/tb})

# Amdahl model for a same-checkpoint, fixed workload only. Do not present it as
# a full-training prediction because the fixed checkpoint has different Gaussian
# count trajectories and the iteration-level workload changes during densification.
fixed=read_csv(RESULTS/'ssim_bottleneck_baseline_fixed.csv')
def mean_metric(metric):
    return statistics.mean(float(r['mean_ms']) for r in fixed if r['metric']==metric)
fixed_full=mean_metric('full_iteration_no_densification_eval_save')
ssim_fwd=mean_metric('original_ssim_forward')
ssim_bwd=mean_metric('original_ssim_backward')
f_arc=base_kernel_mean/fixed_full
f_ssim=(ssim_fwd+ssim_bwd)/fixed_full
s_arc=base_kernel_mean/swb_kernel_mean
torch_total=float(fixed_ssim['torch']['total']['torch_mean_ms'])
fused_total=float(fixed_ssim['fused']['total']['fused_mean_ms'])
s_ssim=torch_total/fused_total
predicted=1/((1-f_arc-f_ssim)+f_arc/s_arc+f_ssim/s_ssim)
amdahl_path=RESULTS/'amdahl_analysis.csv'
if amdahl_path.exists(): raise FileExistsError(amdahl_path)
with amdahl_path.open('w',newline='') as f:
    fields=['scope','fixed_interval_ms','f_arc','f_ssim','s_arc_local','s_ssim_local','amdahl_predicted_speedup',
        'measured_cuda_event_iteration_speedup','measured_training_loop_speedup','measured_e2e_speedup',
        'assumptions']
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
    w.writerow({'scope':'Fixed checkpoint training-like interval plus separate full-training observations',
        'fixed_interval_ms':fixed_full,'f_arc':f_arc,'f_ssim':f_ssim,'s_arc_local':s_arc,
        's_ssim_local':s_ssim,'amdahl_predicted_speedup':predicted,
        'measured_cuda_event_iteration_speedup':by_group['A']['cuda_event_iteration_mean_ms_mean']/by_group['D']['cuda_event_iteration_mean_ms_mean'],
        'measured_training_loop_speedup':ta/tb if False else by_group['A']['training_loop_time_s_mean']/by_group['D']['training_loop_time_s_mean'],
        'measured_e2e_speedup':ta/td,
        'assumptions':'f shares are fixed-checkpoint component means divided by fixed no-densification iteration Event time; local speeds are fixed-input operator/kernel measurements. Amdahl value is not a full-training prediction; training values include changing Gaussian counts and loop overhead.'})

print(f'wrote {raw_path}, {summary_path}, {inter_path}, {amdahl_path}')
for s in summaries:
    print(s['method'],f"E2E={s['training_time_s_mean']:.3f} +/- {s['training_time_s_sample_sd']:.3f}s",
        f"Loop={s['training_loop_time_s_mean']:.3f} +/- {s['training_loop_time_s_sample_sd']:.3f}s",
        f"Event={s['cuda_event_iteration_mean_ms_mean']:.3f} +/- {s['cuda_event_iteration_mean_ms_sample_sd']:.3f}ms",
        f"PSNR={s['psnr_mean']:.5f} +/- {s['psnr_sample_sd']:.5f}",
        f"SSIM={s['ssim_mean']:.6f} +/- {s['ssim_sample_sd']:.6f}",
        f"LPIPS={s['lpips_mean']:.6f} +/- {s['lpips_sample_sd']:.6f}")
print('interaction',interaction,'SE',interaction_se,'block SD',statistics.stdev(block_interactions))
