#!/usr/bin/env python3
"""Aggregate fixed-workload timing, kernel samples, and gradient validation."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

METHOD_ORDER = ['baseline', 'sw_b', 'sw_s']
THRESHOLDS = [0,4,8,12,16,20,24,28,32]

def csv_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def q95(values):
    values=sorted(values)
    if not values: return None
    pos=0.95*(len(values)-1)
    lo=int(pos); hi=min(lo+1,len(values)-1); frac=pos-lo
    return values[lo]*(1-frac)+values[hi]*frac

def fmt(v):
    if v is None or not math.isfinite(float(v)): return 'NA'
    # Significant-digit formatting preserves small but real gradient errors
    # (mean absolute differences are around 1e-14 for this large parameter set).
    return f'{float(v):.12g}'

def sd(values):
    return stdev(values) if len(values)>1 else None

def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage-root',type=Path,required=True)
    ap.add_argument('--scene',default='playroom')
    args=ap.parse_args()
    stage=args.stage_root.resolve()
    raw_root=stage/'results'/'threshold_raw'/args.scene
    latency_rows=[]; kernel_rows=[]; gradient_rows=[]
    for complete in sorted(raw_root.glob('*/*/rep_*/attempt_*/complete.txt')):
        attempt=complete.parent
        for filename,dest in [('latency.csv',latency_rows),('kernel.csv',kernel_rows),('gradient.csv',gradient_rows)]:
            path=attempt/filename
            if path.exists(): dest.extend(csv_rows(path))
    if not latency_rows:
        raise SystemExit(f'No complete benchmark output under {raw_root}')
    write_csv(stage/'results'/'threshold_latency_raw.csv',latency_rows,list(latency_rows[0]))
    write_csv(stage/'results'/'threshold_kernel_raw.csv',kernel_rows,list(kernel_rows[0]))
    write_csv(stage/'results'/'gradient_validation.csv',gradient_rows,list(gradient_rows[0]))

    by_process=defaultdict(list)
    by_view=defaultdict(list)
    for row in latency_rows:
        key=(row['method'],row['threshold'],row['rep'])
        val=float(row['backward_cuda_ms'])
        by_process[key].append(val)
        by_view[(row['method'],row['threshold'],row['view_index'],row['view_name'],row['rep'])].append(val)
    process_means={k:mean(v) for k,v in by_process.items()}
    all_samples=defaultdict(list)
    for row in latency_rows:
        all_samples[(row['method'],row['threshold'])].append(float(row['backward_cuda_ms']))

    kernel_by_process_view=defaultdict(list)
    for row in kernel_rows:
        k=(row['method'],row['threshold'],row['rep'],row['view_index'],row['view_name'])
        kernel_by_process_view[k].append(float(row['kernel_time_us'])/1000.0)
    kernel_process_view={k:sum(v) for k,v in kernel_by_process_view.items()}
    kernel_samples=defaultdict(list)
    for (method,threshold,rep,view_idx,view_name),value in kernel_process_view.items():
        kernel_samples[(method,threshold)].append(value)
    kernel_process_means=defaultdict(list)
    for (method,threshold,rep,view_idx,view_name),value in kernel_process_view.items():
        kernel_process_means[(method,threshold,rep)].append(value)
    kernel_process_means={k:mean(v) for k,v in kernel_process_means.items()}

    base_latency_samples=all_samples.get(('baseline','8'),[])
    base_latency_mean=mean(base_latency_samples) if base_latency_samples else None
    base_kernel=kernel_samples.get(('baseline','8'),[])
    base_kernel_mean=mean(base_kernel) if base_kernel else None
    threshold_summary=[]
    configurations=[('baseline','8')]+[(m,str(t)) for m in ('sw_b','sw_s') for t in THRESHOLDS]
    views=sorted({(r['view_index'],r['view_name']) for r in latency_rows},key=lambda x:int(x[0]))
    for method,threshold in configurations:
        vals=all_samples.get((method,threshold),[])
        runkeys=sorted(k for k in process_means if k[:2]==(method,threshold))
        run_values=[process_means[k] for k in runkeys]
        per_view_pooled_means=[]
        per_view_repeat_sds=[]
        within_process_view_sds=[]
        for view_idx,view_name in views:
            view_samples=[]; view_run_means=[]
            for rep in ('1','2','3'):
                samples_for_run=by_view.get((method,threshold,view_idx,view_name,rep),[])
                if samples_for_run:
                    view_samples.extend(samples_for_run)
                    view_run_means.append(mean(samples_for_run))
                    if len(samples_for_run)>1:
                        within_process_view_sds.append(stdev(samples_for_run))
            if view_samples:
                per_view_pooled_means.append(mean(view_samples))
            if len(view_run_means)>1:
                per_view_repeat_sds.append(stdev(view_run_means))
        if method=='baseline':
            run_speedups=[1.0 for _ in runkeys]
        else:
            run_speedups=[]
            for (_,_,rep) in runkeys:
                base=process_means.get(('baseline','8',rep))
                current=process_means[(method,threshold,rep)]
                if base and current: run_speedups.append(base/current)
        kvals=kernel_samples.get((method,threshold),[])
        kmeans=[kernel_process_means[k] for k in sorted(kernel_process_means) if k[:2]==(method,threshold)]
        if method=='baseline': kernel_speedups=[1.0 for _ in kmeans]
        else:
            kernel_speedups=[]
            for key in sorted(k for k in kernel_process_means if k[:2]==(method,threshold)):
                base=kernel_process_means.get(('baseline','8',key[2]))
                current=kernel_process_means[key]
                if base and current: kernel_speedups.append(base/current)
        threshold_summary.append({
            'scene':args.scene,'method':method,'threshold':'NA' if method=='baseline' else int(threshold),
            'processes':len(run_values),'backward_samples':len(vals),
            'full_backward_mean_ms':fmt(mean(vals) if vals else None),
            'full_backward_median_ms':fmt(median(vals) if vals else None),
            'full_backward_sample_sd_ms':fmt(sd(vals)),
            'full_backward_p95_ms':fmt(q95(vals)),
            'process_mean_sd_between_reps_ms':fmt(sd(run_values)),
            'view_mean_sd_across_5_views_ms':fmt(sd(per_view_pooled_means)),
            'within_process_view_sample_sd_ms_mean':fmt(mean(within_process_view_sds) if within_process_view_sds else None),
            'per_view_process_sd_mean_ms':fmt(mean(per_view_repeat_sds) if per_view_repeat_sds else None),
            'full_backward_sample_sd_scope':'pooled over iteration samples; see separate process and per-view SD fields',
            'baseline_full_backward_mean_ms':fmt(base_latency_mean),
            'full_backward_speedup_mean_of_paired_reps':fmt(mean(run_speedups) if run_speedups else None),
            'full_backward_speedup_sd_between_reps':fmt(sd(run_speedups)),
            'kernel_profile_samples':len(kvals),
            'backward_kernel_mean_ms':fmt(mean(kvals) if kvals else None),
            'backward_kernel_median_ms':fmt(median(kvals) if kvals else None),
            'backward_kernel_sample_sd_ms':fmt(sd(kvals)),
            'backward_kernel_p95_ms':fmt(q95(kvals)),
            'kernel_process_mean_sd_between_reps_ms':fmt(sd(kmeans)),
            'baseline_backward_kernel_mean_ms':fmt(base_kernel_mean),
            'backward_kernel_speedup_mean_of_paired_reps':fmt(mean(kernel_speedups) if kernel_speedups else None),
            'backward_kernel_speedup_sd_between_reps':fmt(sd(kernel_speedups)),
        })
    summary_fields=list(threshold_summary[0])
    write_csv(stage/'results'/'threshold_ablation.csv',threshold_summary,summary_fields)

    per_view_rows=[]
    for method,threshold in configurations:
        for view_idx,view_name in views:
            samples=[]; run_means=[]; run_sds=[]
            for rep in ('1','2','3'):
                vals=by_view.get((method,threshold,view_idx,view_name,rep),[])
                if vals:
                    samples.extend(vals); run_means.append(mean(vals))
                    if len(vals)>1: run_sds.append(stdev(vals))
            per_view_rows.append({'scene':args.scene,'method':method,
                'threshold':'NA' if method=='baseline' else int(threshold),
                'view_index':view_idx,'view_name':view_name,'samples':len(samples),
                'mean_ms':fmt(mean(samples) if samples else None),'median_ms':fmt(median(samples) if samples else None),
                'sample_sd_ms':fmt(sd(samples)),'p95_ms':fmt(q95(samples)),
                'within_process_sample_sd_mean_ms':fmt(mean(run_sds) if run_sds else None),
                'process_mean_sd_between_reps_ms':fmt(sd(run_means))})
    write_csv(stage/'results'/'threshold_latency_by_view.csv',per_view_rows,list(per_view_rows[0]))

    # Separate process-repeat variability from variation among the five camera views.
    err_groups=defaultdict(lambda:defaultdict(list))
    for r in gradient_rows:
        err_groups[(r['method'],r['threshold'])][(r['view_index'],r['view_name'],r['rep'])].append(r)
    gradient_summary=[]
    for method,threshold in configurations:
        group=err_groups.get((method,threshold),{})
        view_runs=defaultdict(list)
        max_abs=[]; mean_abs=[]; rel=[]; finite=True
        for (view_idx,view_name,rep),rs in group.items():
            for r in rs:
                finite=finite and r['finite'].strip().lower()=='true'
                max_abs.append(float(r['maximum_absolute_error']))
                mean_abs.append(float(r['mean_absolute_error']))
                rel.append(float(r['relative_l2_error']))
                view_runs[(view_idx,view_name)].append(float(r['relative_l2_error']))
        per_view_means=[mean(v) for _,v in sorted(view_runs.items())]
        per_view_repeat_sds=[sd(v) for v in view_runs.values() if len(v)>1]
        gradient_summary.append({'scene':args.scene,'method':method,
            'threshold':'NA' if method=='baseline' else int(threshold),
            'gradient_checks':len(rel),'all_gradients_finite':finite if rel else 'NA',
            'maximum_absolute_error_max':fmt(max(max_abs) if max_abs else None),
            'mean_absolute_error_mean':fmt(mean(mean_abs) if mean_abs else None),
            'relative_l2_mean_across_views':fmt(mean(per_view_means) if per_view_means else None),
            'relative_l2_sd_across_views':fmt(sd(per_view_means)),
            'relative_l2_sd_between_reps_mean_per_view':fmt(mean(per_view_repeat_sds) if per_view_repeat_sds else None),
            'reference':'baseline fixed PLY, same camera and loss; per-view baseline rep1 gradient'})
    write_csv(stage/'results'/'gradient_validation_summary.csv',gradient_summary,list(gradient_summary[0]))
    print(f'latency samples={len(latency_rows)}, profiled kernel rows={len(kernel_rows)}, gradient rows={len(gradient_rows)}')
    print(f'Wrote {stage}/results/threshold_ablation.csv and per-view/gradient summaries')

if __name__=='__main__': main()
