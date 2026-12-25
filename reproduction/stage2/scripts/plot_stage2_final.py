#!/usr/bin/env python3
"""Create cross-scene, multi-level, memory and quality PNG/PDF figures."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

M=['baseline','sw_b','sw_s']; L={'baseline':'Baseline','sw_b':'SW-B','sw_s':'SW-S'}
C={'baseline':'#333333','sw_b':'#E68613','sw_s':'#4477AA'}
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def num(x):
    try:
        v=float(x);return v if np.isfinite(v) else None
    except (ValueError,TypeError):return None
def save(fig,out,name):
    fig.tight_layout();fig.savefig(out/f'{name}.png',dpi=320,bbox_inches='tight');fig.savefig(out/f'{name}.pdf',bbox_inches='tight');plt.close(fig)
def style(ax):
    ax.grid(axis='y',color='#d7d7d7',linewidth=.6);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage-root',type=Path,required=True);a=ap.parse_args();root=a.stage_root.resolve();out=root/'figures';out.mkdir(parents=True,exist_ok=True)
    repeated=read(root/'results/repeated_runs.csv'); summary=read(root/'results/repeated_runs_summary.csv')
    cross=read(root/'results/cross_scene_benchmark.csv'); quality=read(root/'results/cross_scene_quality.csv')
    thresholds=read(root/'results/threshold_ablation.csv'); amdahl=read(root/'results/amdahl_analysis.csv')
    stage_profile=read(root/'results/training_stage_profile.csv')
    # Cross-scene end-to-end and controlled raster-kernel speedups.
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for ax,key,title in [(axs[0],'e2e_speedup_vs_baseline','End-to-end training'),(axs[1],'backward_speedup_vs_baseline','Backward rasterization kernel')]:
        xs=np.arange(3);w=.34
        for j,scene in enumerate(['playroom','drjohnson']):
            rs=([next(r for r in summary if r['method']==m and r['metric']=='end_to_end_speedup_vs_baseline') for m in M]
                if scene=='playroom' and key.startswith('e2e') else None)
            if scene=='playroom':
                if key.startswith('e2e'): vals=[num(r['mean']) for r in rs]
                else:
                    vals=[1.0]+[num(next(r for r in thresholds if r['method']==m and r['threshold']=='8')['backward_kernel_speedup_mean_of_paired_reps']) for m in M[1:]]
            else:
                vals=[num(r[key]) for r in cross]
            ax.bar(xs+(j-.5)*w,vals,width=w,label=scene.title(),color=['#8FBC8F','#72A0C1'][j],edgecolor='#333',linewidth=.5)
        ax.axhline(1,color='#333',linestyle=':',linewidth=1);ax.set_xticks(xs,[L[m] for m in M]);ax.set_ylabel('Speedup over Baseline (×)');ax.set_title(title);ax.legend(frameon=False);style(ax)
    fig.suptitle('ARC-SW acceleration across scenes (Playroom: 3-run mean; DrJohnson: one training run)')
    save(fig,out,'cross_scene_speedup')
    # Quality: Playroom bars with between-run SD; DrJohnson one-run values, no run-level error bar.
    fig,axs=plt.subplots(1,3,figsize=(12,4.2))
    for ax,(metric,label) in zip(axs,[('PSNR','PSNR (dB) ↑'),('SSIM','SSIM ↑'),('LPIPS','LPIPS ↓')]):
        xs=np.arange(3);w=.34
        for j,scene in enumerate(['playroom','drjohnson']):
            if scene=='playroom':
                vals=[];errs=[]
                for m in M:
                    r=next(r for r in summary if r['method']==m and r['metric']==metric)
                    vals.append(num(r['mean']));errs.append(num(r['sample_sd_between_runs']) or 0)
            else:
                vals=[num(next(r for r in quality if r['method']==m)[metric]) for m in M];errs=[0]*3
            ax.bar(xs+(j-.5)*w,vals,width=w,yerr=errs,capsize=3,label=scene.title(),color=['#8FBC8F','#72A0C1'][j],edgecolor='#333',linewidth=.5)
        ax.set_xticks(xs,[L[m] for m in M]);ax.set_title(label);ax.set_ylabel(label);ax.legend(frameon=False,fontsize=8);style(ax)
    fig.suptitle('Reconstruction quality (Playroom error bars: SD across 3 runs; DrJohnson: n=1)')
    save(fig,out,'cross_scene_quality')
    # GPU memory: sampled 1-second peak; repeated-run error bars where available.
    fig,ax=plt.subplots(figsize=(7,4.5));xs=np.arange(3);w=.34
    for j,scene in enumerate(['playroom','drjohnson']):
        if scene=='playroom':
            vals=[num(next(r for r in summary if r['method']==m and r['metric']=='peak_gpu_memory_mb')['mean']) for m in M]
            errs=[num(next(r for r in summary if r['method']==m and r['metric']=='peak_gpu_memory_mb')['sample_sd_between_runs']) or 0 for m in M]
        else: vals=[num(r['peak_gpu_memory_mb']) for r in cross];errs=[0]*3
        ax.bar(xs+(j-.5)*w,vals,width=w,yerr=errs,capsize=3,label=scene.title(),color=['#8FBC8F','#72A0C1'][j],edgecolor='#333',linewidth=.5)
    ax.set_xticks(xs,[L[m] for m in M]);ax.set_ylabel('Sampled Peak GPU Memory (MiB)');ax.set_title('GPU memory usage');ax.legend(frameon=False);style(ax);save(fig,out,'cross_scene_memory')
    # Multi-level speedups; only actual measured levels are plotted. Kernel/full backward
    # use the fixed-state five-view experiment, distinct from the repeated training runs.
    actual={}
    for m in M:
        q={}
        if m=='baseline':
            for key in ['end_to_end_speedup_vs_baseline','training_loop_speedup_vs_baseline','cuda_event_interval_speedup_vs_baseline']:q[key]=1.0
            q['full_backward_speedup_mean_of_paired_reps']=1.0;q['backward_kernel_speedup_mean_of_paired_reps']=1.0
        else:
            q['end_to_end_speedup_vs_baseline']=num(next(r for r in summary if r['method']==m and r['metric']=='end_to_end_speedup_vs_baseline')['mean'])
            q['training_loop_speedup_vs_baseline']=num(next(r for r in summary if r['method']==m and r['metric']=='training_loop_speedup_vs_baseline')['mean'])
            q['cuda_event_interval_speedup_vs_baseline']=num(next(r for r in summary if r['method']==m and r['metric']=='cuda_event_interval_speedup_vs_baseline')['mean'])
            t=next(r for r in thresholds if r['method']==m and r['threshold']=='8')
            q['full_backward_speedup_mean_of_paired_reps']=num(t['full_backward_speedup_mean_of_paired_reps'])
            q['backward_kernel_speedup_mean_of_paired_reps']=num(t['backward_kernel_speedup_mean_of_paired_reps'])
        actual[m]=q
    stages=[('backward_kernel_speedup_mean_of_paired_reps','Rasterizer kernel\n(fixed state)'),('full_backward_speedup_mean_of_paired_reps','Full backward\n(fixed state)'),('cuda_event_interval_speedup_vs_baseline','CUDA Event\n(iteration)'),('training_loop_speedup_vs_baseline','Training loop'),('end_to_end_speedup_vs_baseline','End-to-end')]
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(stages));w=.25
    for i,m in enumerate(M):
        vals=[actual[m][k] for k,_ in stages]
        ax.bar(x+(i-1)*w,vals,width=w,label=L[m],color=C[m],edgecolor='#333',linewidth=.4)
    ax.axhline(1,color='#333',linestyle=':',linewidth=1);ax.set_xticks(x,[s[1] for s in stages]);ax.set_ylabel('Speedup over Baseline (×)');ax.set_title('Speedup by measurement scope (Playroom)');ax.legend(frameon=False,ncol=3);style(ax)
    ax.text(.01,.02,'Fixed-state values use 5 views × 3 processes; training values use 3 independent runs.',transform=ax.transAxes,fontsize=8)
    save(fig,out,'multi_level_speedup')
    # Amdahl measured/predicted/observed comparison from complete 7000-step instrumentation.
    fig,ax=plt.subplots(figsize=(8,4.7));x=np.arange(2);w=.22
    for i,m in enumerate(M[1:]):
        r=next(q for q in amdahl if q['method']==m)
        vals=[num(r['amdahl_predicted_iteration_event_speedup']),num(r['profile_iteration_event_speedup_vs_baseline']),num(r['formal_repeated_training_loop_speedup'])]
        # Three bars per optimized mode: model prediction, instrumented profile, formal runs.
        for j,v in enumerate(vals):
            ax.bar(i+(j-1)*w,v,width=w,color=[C[m],'#999999','#222222'][j],edgecolor='#333',linewidth=.4,
                   label=['Amdahl prediction','Instrumented profile','Formal repeated runs'][j] if i==0 else None)
    ax.set_xticks(x,['SW-B','SW-S']);ax.set_ylabel('Training-loop speedup (×)');ax.set_title('Amdahl model vs measured iteration speedup');ax.legend(frameon=False);style(ax)
    ax.text(.01,.02,'Amdahl uses measured backward fraction and full 7000-step backward CUDA Event totals.',transform=ax.transAxes,fontsize=8)
    save(fig,out,'amdahl_speedup')
    fig,ax=plt.subplots(figsize=(7.5,4.6));stages=['early','middle','late']
    for m in M:
        rs=[next(r for r in stage_profile if r['method']==m and r['stage']==s) for s in stages]
        ax.errorbar(stages,[num(r['backward_cuda_event_mean_ms']) for r in rs],
                    yerr=[num(r['backward_cuda_event_sample_sd_ms']) for r in rs],
                    marker='o',capsize=3,linewidth=1.8,color=C[m],label=L[m])
    ax.set_xlabel('Training stage (100 iterations each)');ax.set_ylabel('Backward CUDA Event time (ms)')
    ax.set_title('Backward latency across full-training stages');ax.legend(frameon=False);style(ax)
    ax.text(.01,.02,'Error bars: SD across 100 iterations; Gaussian counts were recorded at initialization and final save only.',transform=ax.transAxes,fontsize=8)
    save(fig,out,'training_stage_profile')

if __name__=='__main__':main()
