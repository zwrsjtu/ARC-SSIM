#!/usr/bin/env python3
"""Merge fixed-view backward measurements into the three Playroom run rows."""
import argparse,csv
from collections import defaultdict
from pathlib import Path
from statistics import mean,median,stdev

RUNS=['r1','r2','r3']; METHODS=['baseline','sw_b','sw_s']
def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def fmt(x):return 'NA' if x is None else f'{x:.9f}'
def write(path,rows,fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage-root',type=Path,required=True);a=ap.parse_args();stage=a.stage_root.resolve();raw=stage/'results/repeated_kernel_raw'
    groups={}; raw_lat=[];raw_kernel=[]
    # Explicit glob avoids accepting partial/failed attempts.
    for complete in sorted(raw.glob('r*/*/threshold_8/rep_*/attempt_*/complete.txt')):
        d=complete.parent; method=d.parents[2].name; run_id=d.parents[3].name
        if method not in METHODS or run_id not in RUNS: continue
        lat=read(d/'latency.csv'); ker=read(d/'kernel.csv')
        raw_lat.extend(lat);raw_kernel.extend(ker)
        lvals=[float(r['backward_cuda_ms']) for r in lat]
        kvals=defaultdict(float)
        for r in ker:kvals[(r['view_index'],r['view_name'])]+=float(r['kernel_time_us'])/1000.0
        view_kernel=list(kvals.values())
        groups[(run_id,method)]={'backward_mean':mean(lvals),'backward_median':median(lvals),
            'backward_sd_within':stdev(lvals),'kernel_mean':mean(view_kernel),
            'kernel_sd_views':stdev(view_kernel),'views':len(view_kernel),
            'model_ply_sha256':lat[0]['model_ply_sha256'],
            'backward_samples':len(lvals),'loss_mean':mean(float(r['loss_value']) for r in lat)}
    if len(groups)!=9: raise SystemExit(f'Expected 9 complete run/method profiles, found {len(groups)}')
    rows=[]
    for run_id in RUNS:
        for method in METHODS:
            g=groups[(run_id,method)]
            rows.append({'scene':'playroom','run_id':run_id,'method':method,
                'fixed_test_views':g['views'],'backward_samples':g['backward_samples'],
                'full_backward_cuda_event_mean_ms':fmt(g['backward_mean']),
                'full_backward_cuda_event_median_ms':fmt(g['backward_median']),
                'full_backward_cuda_event_sd_within_run_ms':fmt(g['backward_sd_within']),
                'backward_rasterization_kernel_mean_ms':fmt(g['kernel_mean']),
                'backward_kernel_sd_across_views_ms':fmt(g['kernel_sd_views']),
                'loss_mean':fmt(g['loss_mean']),'model_ply_sha256':g['model_ply_sha256'],
                'scope':'7000-step model checkpoint for this run; 5 fixed test views; no optimizer/densification; profiler kernel capture separate'})
    write(stage/'results/repeated_kernel_profiles.csv',rows)
    # Add measurements to raw repeated-run table by run/method while preserving all existing fields.
    repeated_path=stage/'results/repeated_runs.csv';repeated=read(repeated_path)
    bykey={(r['run_id'],r['method']):r for r in rows}
    for r in repeated:
        p=bykey[(r['run_id'],r['method'])]
        r['fixed_state_full_backward_cuda_event_mean_ms']=p['full_backward_cuda_event_mean_ms']
        r['fixed_state_backward_rasterization_kernel_mean_ms']=p['backward_rasterization_kernel_mean_ms']
        r['fixed_state_backward_kernel_sd_across_views_ms']=p['backward_kernel_sd_across_views_ms']
    write(repeated_path,repeated,list(repeated[0]))
    # Between-run mean and sample SD use the three run-level checkpoint means.
    summary_rows=[]
    for method in METHODS:
        ms=[groups[(r,method)]['backward_mean'] for r in RUNS]
        ks=[groups[(r,method)]['kernel_mean'] for r in RUNS]
        summary_rows.extend([
            {'method':method,'metric':'fixed_state_full_backward_cuda_event_ms','n_runs':3,
             'mean':fmt(mean(ms)),'sample_sd_between_runs':fmt(stdev(ms)),'unit':'ms',
             'scope':'between independent trained checkpoints; each mean pools 5 fixed views × 50 samples'},
            {'method':method,'metric':'backward_rasterization_kernel_time_ms','n_runs':3,
             'mean':fmt(mean(ks)),'sample_sd_between_runs':fmt(stdev(ks)),'unit':'ms',
             'scope':'between independent trained checkpoints; each mean averages 5 per-view PyTorch Profiler captures'}])
    base_b=mean(groups[(r,'baseline')]['backward_mean'] for r in RUNS)
    base_k=mean(groups[(r,'baseline')]['kernel_mean'] for r in RUNS)
    for method in METHODS:
        mb=mean(groups[(r,method)]['backward_mean'] for r in RUNS)
        mk=mean(groups[(r,method)]['kernel_mean'] for r in RUNS)
        summary_rows.extend([
            {'method':method,'metric':'fixed_state_full_backward_speedup_vs_baseline','n_runs':3,
             'mean':fmt(base_b/mb),'sample_sd_between_runs':'NA','unit':'×','scope':'ratio of method mean to baseline mean'},
            {'method':method,'metric':'backward_rasterization_kernel_speedup_vs_baseline','n_runs':3,
             'mean':fmt(base_k/mk),'sample_sd_between_runs':'NA','unit':'×','scope':'ratio of method mean to baseline mean'}])
    summary_path=stage/'results/repeated_kernel_summary.csv';write(summary_path,summary_rows)
    base_summary=read(stage/'results/repeated_runs_summary.csv')
    keep=[r for r in base_summary if r['metric'] not in {x['metric'] for x in summary_rows}]
    write(stage/'results/repeated_runs_summary.csv',keep+summary_rows,['method','metric','n_runs','mean','sample_sd_between_runs','unit','scope'])
    write(stage/'results/repeated_kernel_latency_raw.csv',raw_lat)
    write(stage/'results/repeated_kernel_profiler_raw.csv',raw_kernel)
    print(f'Wrote checkpoint kernel profiles and merged metrics; {len(raw_lat)} event samples, {len(raw_kernel)} profiler rows')
if __name__=='__main__':main()
