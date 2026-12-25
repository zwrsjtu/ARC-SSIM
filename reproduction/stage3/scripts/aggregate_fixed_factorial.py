#!/usr/bin/env python3
"""Summarize same-checkpoint component timing; CPU-only and view-level SD."""
import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / 'reproduction/stage3/results'
GROUPS = {'A':'Baseline / Torch','B':'SW-B / Torch','C':'Baseline / Fused','D':'SW-B / Fused'}

def read(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

out=[]
for group, condition in GROUPS.items():
    path=RESULTS/f'factorial_fixed_{group}.csv'
    prof=RESULTS/f'factorial_fixed_{group}_profiler.csv'
    data=read(path)
    for metric in sorted({r['metric'] for r in data}):
        by_view={}
        for r in data:
            if r['metric']==metric: by_view[r['view_name']]=float(r['mean_ms'])
        xs=list(by_view.values())
        out.append({'group':group,'condition':condition,'metric':metric,'n_views':len(xs),
                    'mean_ms':statistics.mean(xs),'sd_across_view_means_ms':statistics.stdev(xs)})
    kernels=read(prof)
    xs=[float(r['profiler_self_cuda_us'])/1000 for r in kernels]
    out.append({'group':group,'condition':condition,'metric':'backward_rasterization_target_kernel_profiler_self',
                'n_views':len(xs),'mean_ms':statistics.mean(xs),
                'sd_across_view_means_ms':statistics.stdev(xs)})

path=RESULTS/'factorial_fixed_summary.csv'
if path.exists(): raise FileExistsError(path)
with path.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for r in out:
    if r['metric'] in ('full_loss_backward_only','torch_ssim_forward','fused_ssim_forward',
                       'torch_ssim_backward','fused_ssim_backward',
                       'backward_rasterization_event_upstream_ones',
                       'backward_rasterization_target_kernel_profiler_self',
                       'optimizer_step','full_iteration_no_densification_eval_save'):
        print(r['group'],r['metric'],f"{r['mean_ms']:.4f} +/- {r['sd_across_view_means_ms']:.4f} ms")
print(f'Wrote {path}')
