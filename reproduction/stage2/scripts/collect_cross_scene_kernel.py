#!/usr/bin/env python3
"""Summarize fixed-state kernel and full-backward measurements for a scene."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev
import math

def read(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def p95(values):
    x=sorted(values); pos=.95*(len(x)-1); lo=int(pos); hi=min(lo+1,len(x)-1); return x[lo]*(1-(pos-lo))+x[hi]*(pos-lo)
def fmt(v): return 'NA' if v is None or not math.isfinite(float(v)) else f'{float(v):.9f}'
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--stage-root',type=Path,required=True); ap.add_argument('--scene',default='drjohnson'); args=ap.parse_args()
    root=args.stage_root.resolve()/'results'/'threshold_raw'/args.scene
    kernel=defaultdict(list); latency=defaultdict(list); gradients=[]; counts={}
    for complete in sorted(root.glob('*/threshold_8/rep_*/attempt_*/complete.txt')):
        method=complete.parents[3].name; rep=complete.parents[1].name.removeprefix('rep_'); d=complete.parent
        for row in read(d/'latency.csv'): latency[(method,rep)].append(float(row['backward_cuda_ms']))
        kval=defaultdict(float)
        for row in read(d/'kernel.csv'):
            kval[(row['view_index'],row['view_name'])]+=float(row['kernel_time_us'])/1000
        for view,value in kval.items(): kernel[(method,rep)].append(value)
        gradients.extend(read(d/'gradient.csv'))
        if (d/'gradient.csv').exists():
            for row in read(d/'gradient.csv'):
                counts[method]=int(row['gaussian_count'])
    base_k=mean([x for (m,_),vs in kernel.items() if m=='baseline' for x in vs])
    base_b=mean([x for (m,_),vs in latency.items() if m=='baseline' for x in vs])
    rows=[]
    for method in ('baseline','sw_b','sw_s'):
        ks=[x for (m,_),vs in kernel.items() if m==method for x in vs]
        bs=[x for (m,_),vs in latency.items() if m==method for x in vs]
        run_k=[mean(vs) for (m,_),vs in sorted(kernel.items()) if m==method]
        run_b=[mean(vs) for (m,_),vs in sorted(latency.items()) if m==method]
        rows.append({'scene':args.scene,'method':method,'threshold':8,'replicates':len(run_k),
                     'views_per_rep':5,'kernel_samples':len(ks),'backward_kernel_mean_ms':fmt(mean(ks) if ks else None),
                     'backward_kernel_median_ms':fmt(median(ks) if ks else None),
                     'backward_kernel_sample_sd_ms':fmt(stdev(ks) if len(ks)>1 else None),
                     'backward_kernel_p95_ms':fmt(p95(ks) if ks else None),
                     'kernel_process_mean_sd_ms':fmt(stdev(run_k) if len(run_k)>1 else None),
                     'kernel_speedup_vs_baseline':fmt(base_k/mean(ks) if ks and mean(ks)>0 else None),
                     'full_backward_samples':len(bs),'full_backward_mean_ms':fmt(mean(bs) if bs else None),
                     'full_backward_median_ms':fmt(median(bs) if bs else None),
                     'full_backward_sample_sd_ms':fmt(stdev(bs) if len(bs)>1 else None),
                     'full_backward_p95_ms':fmt(p95(bs) if bs else None),
                     'full_backward_process_mean_sd_ms':fmt(stdev(run_b) if len(run_b)>1 else None),
                     'full_backward_speedup_vs_baseline':fmt(base_b/mean(bs) if bs and mean(bs)>0 else None),
                     'common_model_gaussian_count':counts.get(method,'NA')})
    out=args.stage_root.resolve()/'results'/'cross_scene_fixed_workload.csv'
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'Wrote {out}; gradient records={len(gradients)}')
if __name__=='__main__': main()
