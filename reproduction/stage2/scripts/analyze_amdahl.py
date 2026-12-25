#!/usr/bin/env python3
"""Compute measured layer speedups and scope-aware Amdahl quantities."""
import argparse,csv,re
from pathlib import Path
from statistics import mean, median, stdev
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

METHODS=['baseline','sw_b','sw_s']
def readcsv(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def writecsv(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def fmt(x): return 'NA' if x is None else f'{x:.9f}'
def scalar_data(model):
    acc=EventAccumulator(str(model),size_guidance={'scalars':0});acc.Reload()
    if 'iter_time' not in acc.Tags().get('scalars',[]): raise RuntimeError(f'No iter_time scalars at {model}')
    it=acc.Scalars('iter_time')
    if 'total_points' not in acc.Tags().get('scalars',[]): raise RuntimeError(f'No Gaussian count scalars at {model}')
    points=acc.Scalars('total_points')
    return ({int(x.step):float(x.value) for x in it},{int(x.step):float(x.value) for x in points})
def backward_times(path):
    with path.open(newline='') as f: return [float(r['backward_cuda_event_ms']) for r in csv.DictReader(f)]
def model_counts(model,log):
    text=log.read_text(errors='replace')
    found=re.search(r'Number of points at initialisation\s*:\s*(\d+)',text)
    initial=int(found.group(1)) if found else None
    ply=model/'point_cloud/iteration_7000/point_cloud.ply'; final=None
    if ply.exists():
        with ply.open('rb') as f:
            for line in f:
                if line.startswith(b'element vertex '): final=int(line.split()[-1]); break
                if line.strip()==b'end_header': break
    return initial,final
def amdahl(fraction,speedup):
    return 1.0/((1.0-fraction)+fraction/speedup)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo-root',type=Path,required=True);args=ap.parse_args()
    root=args.repo_root.resolve();stage=root/'reproduction/stage2';sumrows=readcsv(stage/'results/repeated_runs_summary.csv')
    def summary(method,key): return float(next(r['mean'] for r in sumrows if r['method']==method and r['metric']==key))
    train={};
    for method in METHODS:
        model=root/f'output/playroom/stage2/amdahl/{method}'
        init_count,final_count=model_counts(model,stage/'logs/amdahl'/f'train_{method}.log')
        it,points=scalar_data(model); bw=backward_times(model/'backward_timing.csv')
        if len(it)!=7000 or len(bw)!=7000: raise RuntimeError(f'{method} profile coverage: iter={len(it)}, backward={len(bw)} (expected 7000)')
        wall_s=float((stage/'logs/amdahl'/f'wall_{method}.txt').read_text().strip())
        iter_sum_ms=sum(it.values()); backward_sum_ms=sum(bw)
        train[method]={'event_iter':it,'backward':bw,'iter_sum_ms':iter_sum_ms,'backward_sum_ms':backward_sum_ms,
                       'backward_fraction':backward_sum_ms/iter_sum_ms,
                       'e2e_wall_s':wall_s,'backward_fraction_e2e':backward_sum_ms/(wall_s*1000),
                       'event_iter_mean_ms':mean(it.values()),'backward_mean_ms':mean(bw),
                       'iter_by_step':it,'points_by_step':points,
                       'initial_gaussian_count':init_count,'final_gaussian_count':final_count}
    baseline_fraction=train['baseline']['backward_fraction']
    p2=readcsv(stage/'results/threshold_ablation.csv')
    p2b=next(r for r in p2 if r['method']=='baseline')
    p2method={r['method']:r for r in p2 if r['threshold']=='8'}
    rows=[]
    for method in METHODS:
        p=train[method]
        prof_loop_speed=train['baseline']['iter_sum_ms']/p['iter_sum_ms']
        full_bwd_speed=train['baseline']['backward_sum_ms']/p['backward_sum_ms']
        pred=amdahl(baseline_fraction,full_bwd_speed)
        e2e_pred=amdahl(train['baseline']['backward_fraction_e2e'],full_bwd_speed)
        profile_e2e_speed=train['baseline']['e2e_wall_s']/p['e2e_wall_s']
        formal_loop=summary(method,'training_loop_speedup_vs_baseline')
        formal_event=summary(method,'cuda_event_interval_speedup_vs_baseline')
        formal_e2e=summary(method,'end_to_end_speedup_vs_baseline')
        kernel_speed=float(p2method[method]['backward_kernel_speedup_mean_of_paired_reps']) if method!='baseline' else 1.0
        effective_e2e=None
        if method!='baseline' and kernel_speed>1 and formal_e2e>1:
            effective_e2e=(1-1/formal_e2e)/(1-1/kernel_speed)
        rows.append({'method':method,'profile_iterations':len(p['backward']),
            'profile_iteration_event_sum_ms':fmt(p['iter_sum_ms']),'profile_backward_event_sum_ms':fmt(p['backward_sum_ms']),
            'profile_iteration_event_mean_ms':fmt(p['event_iter_mean_ms']),'profile_backward_event_mean_ms':fmt(p['backward_mean_ms']),
            'backward_fraction_of_iteration_event_time':fmt(p['backward_fraction']),
            'baseline_backward_fraction_used_for_prediction':fmt(baseline_fraction),
            'backward_fraction_of_profile_end_to_end_wall':fmt(p['backward_fraction_e2e']),
            'baseline_backward_fraction_e2e_used_for_prediction':fmt(train['baseline']['backward_fraction_e2e']),
            'full_backward_profile_speedup_vs_baseline':fmt(full_bwd_speed),
            'profile_iteration_event_speedup_vs_baseline':fmt(prof_loop_speed),
            'amdahl_predicted_iteration_event_speedup':fmt(pred),
            'profile_prediction_relative_error_pct':fmt(100*(prof_loop_speed-pred)/pred),
            'profile_end_to_end_wall_speedup_vs_baseline':fmt(profile_e2e_speed),
            'amdahl_predicted_end_to_end_speedup':fmt(e2e_pred),
            'formal_repeated_training_loop_speedup':fmt(formal_loop),
            'formal_repeated_cuda_event_interval_speedup':fmt(formal_event),
            'formal_repeated_e2e_speedup':fmt(formal_e2e),
            'fixed_state_raster_kernel_speedup':fmt(kernel_speed),
            'illustrative_effective_e2e_fraction_backsolved':fmt(effective_e2e),
            'notes':'Amdahl predictions use complete 7000-step backward Event coverage. Iteration prediction uses Event iteration denominator; E2E prediction uses instrumented process wall including init, final test evaluation and save. Measurement hook adds Event-record overhead; formal speedups are uninstrumented.'})
    writecsv(stage/'results/amdahl_analysis.csv',rows)
    stage_rows=[]
    windows={'early':(101,200),'middle':(3451,3550),'late':(6901,7000)}
    for stage_name,(start,end) in windows.items():
        per_method={}
        for method in METHODS:
            p=train[method];vals=[];counts=[]
            for step in range(start,end+1):
                idx=step-1
                vals.append(p['backward'][idx])
                if step in p['points_by_step']:counts.append(p['points_by_step'][step])
            per_method[method]={'mean':mean(vals),'sd':stdev(vals),'median':median(vals),
                                'gaussians':mean(counts) if counts else None,'n':len(vals)}
        base=per_method['baseline']['mean']
        for method in METHODS:
            p=per_method[method]
            stage_rows.append({'scene':'playroom','stage':stage_name,'iteration_start':start,'iteration_end':end,
                'method':method,'samples':p['n'],'mean_gaussian_count':fmt(p['gaussians']),
                'initial_gaussian_count':train[method]['initial_gaussian_count'],
                'final_gaussian_count':train[method]['final_gaussian_count'],
                'backward_cuda_event_mean_ms':fmt(p['mean']),'backward_cuda_event_median_ms':fmt(p['median']),
                'backward_cuda_event_sample_sd_ms':fmt(p['sd']),
                'speedup_vs_baseline_same_stage':fmt(base/p['mean'])})
    writecsv(stage/'results/training_stage_profile.csv',stage_rows)
    print(f'Wrote {stage}/results/amdahl_analysis.csv')
    print(f'Wrote {stage}/results/training_stage_profile.csv')
if __name__=='__main__':main()
