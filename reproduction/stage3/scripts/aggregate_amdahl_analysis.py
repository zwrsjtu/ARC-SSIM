#!/usr/bin/env python3
"""Create a scope-explicit Amdahl CSV without replacing the initial estimate."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
RESULTS=ROOT/'reproduction/stage3/results'

def read(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

summary={r['group']:r for r in read(RESULTS/'factorial_summary.csv')}
fixed_rows=read(RESULTS/'factorial_fixed_summary.csv')
old=read(RESULTS/'amdahl_analysis.csv')
fields=list(old[0])
def metric(group, name):
    return float(next(r['mean_ms'] for r in fixed_rows
                      if r['group']==group and r['metric']==name))
torch_ssim=metric('A','torch_ssim_forward')+metric('A','torch_ssim_backward')
fused_ssim=metric('C','fused_ssim_forward')+metric('C','fused_ssim_backward')
fixed_interval=float(next(r['mean_ms'] for r in fixed_rows
                          if r['group']=='A' and r['metric']=='full_iteration_no_densification_eval_save'))
k_a=float(next(r['mean_ms'] for r in fixed_rows
              if r['group']=='A' and r['metric']=='backward_rasterization_target_kernel_profiler_self'))
k_b=float(next(r['mean_ms'] for r in fixed_rows
              if r['group']=='B' and r['metric']=='backward_rasterization_target_kernel_profiler_self'))
f_arc=k_a/fixed_interval
f_ssim=torch_ssim/fixed_interval
s_arc=k_a/k_b
s_ssim=torch_ssim/fused_ssim
prediction=1/((1-f_arc-f_ssim)+f_arc/s_arc+f_ssim/s_ssim)
fixed_d=float(next(r['mean_ms'] for r in fixed_rows
              if r['group']=='D' and r['metric']=='full_iteration_no_densification_eval_save'))
new_rows=[
    {'scope':'Unified same-checkpoint factorial fixed workload (five camera means)',
     'fixed_interval_ms':fixed_interval,'f_arc':f_arc,'f_ssim':f_ssim,'s_arc_local':s_arc,
     's_ssim_local':s_ssim,'amdahl_predicted_speedup':prediction,
     'measured_cuda_event_iteration_speedup':fixed_interval/fixed_d,
     'measured_training_loop_speedup':'NA','measured_e2e_speedup':'NA',
     'assumptions':'One fixed Playroom checkpoint and five same views. f shares use Baseline kernel self time and Torch SSIM fwd+bwd divided by Baseline full fixed interval; local speedups use corresponding measured B/C kernels. Full interval A/D is measured. Model assumes optimized regions do not overlap and other work stays unchanged.'},
    {'scope':'Full training factorial means (n=3; measured ratios only)',
     'fixed_interval_ms':'NA','f_arc':'NA','f_ssim':'NA','s_arc_local':'NA','s_ssim_local':'NA',
     'amdahl_predicted_speedup':'NA',
     'measured_cuda_event_iteration_speedup':float(summary['A']['cuda_event_iteration_mean_ms_mean'])/float(summary['D']['cuda_event_iteration_mean_ms_mean']),
     'measured_training_loop_speedup':float(summary['A']['training_loop_time_s_mean'])/float(summary['D']['training_loop_time_s_mean']),
     'measured_e2e_speedup':float(summary['A']['training_time_s_mean'])/float(summary['D']['training_time_s_mean']),
     'assumptions':'Ratios use three independent full runs per condition. Fixed-checkpoint time fractions and local kernel speedups are intentionally not substituted into a full-training Amdahl prediction.'},
]
path=RESULTS/'amdahl_analysis_v2.csv'
if path.exists(): raise FileExistsError(path)
with path.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(old+new_rows)
for row in new_rows: print(row['scope'],row['amdahl_predicted_speedup'],row['measured_cuda_event_iteration_speedup'],row['measured_training_loop_speedup'],row['measured_e2e_speedup'])
print(f'Wrote {path}')
