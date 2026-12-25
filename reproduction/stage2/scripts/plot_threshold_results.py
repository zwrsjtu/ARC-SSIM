#!/usr/bin/env python3
"""Draw fixed-workload threshold ablation figures (300-DPI PNG and vector PDF)."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS={'baseline':'#333333','sw_b':'#E68613','sw_s':'#4477AA'}
LABELS={'baseline':'Baseline','sw_b':'SW-B','sw_s':'SW-S'}
THRESHOLDS=[0,4,8,12,16,20,24,28,32]

def read(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))
def num(row,key):
    try:
        v=float(row.get(key,'NA'))
        return v if np.isfinite(v) else None
    except (ValueError,TypeError): return None
def save(fig,out,name):
    fig.tight_layout()
    fig.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(out/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)
def optimized_rows(rows,method):
    return sorted([r for r in rows if r['method']==method and r['threshold']!='NA'],key=lambda r:int(r['threshold']))
def err_array(rows,key):
    return np.array([num(r,key) or 0.0 for r in rows])
def style(ax):
    ax.grid(axis='both',color='#d7d7d7',linewidth=.6,alpha=.7)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage-root',type=Path,required=True)
    ap.add_argument('--scene',default='playroom')
    args=ap.parse_args(); stage=args.stage_root.resolve(); out=stage/'figures'; out.mkdir(parents=True,exist_ok=True)
    summary=read(stage/'results'/'threshold_ablation.csv')
    perview=read(stage/'results'/'threshold_latency_by_view.csv')
    grad=read(stage/'results'/'gradient_validation_summary.csv')
    base=next(r for r in summary if r['method']=='baseline')
    base_mean=num(base,'full_backward_mean_ms')

    fig,ax=plt.subplots(figsize=(7.2,4.6))
    ax.axhline(base_mean,color=COLORS['baseline'],linestyle=':',linewidth=1.8,label=f"Baseline ({base_mean:.3f} ms)")
    for method in ('sw_b','sw_s'):
        rs=optimized_rows(summary,method)
        xs=[int(r['threshold']) for r in rs]
        ys=err_array(rs,'full_backward_mean_ms')
        es=err_array(rs,'process_mean_sd_between_reps_ms')
        ax.errorbar(xs,ys,yerr=es,color=COLORS[method],marker='o',capsize=3,linewidth=1.8,label=LABELS[method])
    ax.set_xlabel('Balance Threshold')
    ax.set_ylabel('Full backward latency (ms)')
    ax.set_title(f"{args.scene.title()} fixed-state full backward latency")
    ax.legend(frameon=False)
    style(ax); save(fig,out,'threshold_backward_latency')

    fig,ax=plt.subplots(figsize=(7.2,4.6))
    ax.axhline(1.0,color=COLORS['baseline'],linestyle=':',linewidth=1.5,label='Baseline reference (1.0×)')
    for method in ('sw_b','sw_s'):
        rs=optimized_rows(summary,method)
        xs=[int(r['threshold']) for r in rs]
        ax.errorbar(xs,err_array(rs,'full_backward_speedup_mean_of_paired_reps'),
                    yerr=err_array(rs,'full_backward_speedup_sd_between_reps'),
                    color=COLORS[method],marker='o',linestyle='-',capsize=3,label=f'{LABELS[method]} full backward')
        ax.errorbar(xs,err_array(rs,'backward_kernel_speedup_mean_of_paired_reps'),
                    yerr=err_array(rs,'backward_kernel_speedup_sd_between_reps'),
                    color=COLORS[method],marker='s',linestyle='--',capsize=3,alpha=.82,label=f'{LABELS[method]} raster kernel')
    ax.set_xlabel('Balance Threshold')
    ax.set_ylabel('Speedup over Baseline (×)')
    ax.set_title(f"{args.scene.title()} threshold speedup")
    ax.legend(frameon=False,ncol=2,fontsize=8)
    style(ax); save(fig,out,'threshold_speedup')

    selected=sorted({(int(r['view_index']),r['view_name']) for r in perview if r['method']=='baseline'},key=lambda x:x[0])
    ncols=2; nrows=(len(selected)+ncols-1)//ncols
    fig,axs=plt.subplots(nrows,ncols,figsize=(11.4,3.7*nrows),squeeze=False)
    for ax,(vid,vname) in zip(axs.flat,selected):
        br=next(r for r in perview if r['method']=='baseline' and int(r['view_index'])==vid)
        bmean=num(br,'mean_ms')
        ax.axhline(bmean,color=COLORS['baseline'],linestyle=':',linewidth=1.6,label=f'Baseline ({bmean:.3f} ms)')
        for method in ('sw_b','sw_s'):
            rs=sorted([r for r in perview if r['method']==method and int(r['view_index'])==vid],key=lambda r:int(r['threshold']))
            ax.errorbar([int(r['threshold']) for r in rs],err_array(rs,'mean_ms'),
                        yerr=err_array(rs,'process_mean_sd_between_reps_ms'),
                        color=COLORS[method],marker='o',capsize=2,linewidth=1.4,label=LABELS[method])
        ax.set_title(f'View {vid}: {vname}')
        ax.set_xlabel('Balance Threshold'); ax.set_ylabel('Full backward (ms)')
        style(ax)
    for ax in axs.flat[len(selected):]: ax.remove()
    handles,labels=axs.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.015))
    fig.suptitle(f'{args.scene.title()} latency by fixed test view (error bars: SD across 3 processes)',y=1.01)
    save(fig,out,'threshold_latency_by_view')

    fig,ax=plt.subplots(figsize=(7.2,4.6))
    for method in ('baseline','sw_b','sw_s'):
        rs=sorted([r for r in grad if r['method']==method and r['threshold']!='NA'],key=lambda r:int(r['threshold']))
        if method=='baseline': rs=[r for r in grad if r['method']=='baseline'][:1]
        xs=[(int(r['threshold']) if r['threshold']!='NA' else 8) for r in rs]
        ys=err_array(rs,'relative_l2_mean_across_views')
        es=err_array(rs,'relative_l2_sd_across_views')
        ax.errorbar(xs,ys,yerr=es,color=COLORS[method],marker='o',capsize=3,
                    linestyle=':' if method=='baseline' else '-',label=LABELS[method])
    ax.set_yscale('log')
    ax.set_xlabel('Balance Threshold (Baseline shown at x=8 for reference)')
    ax.set_ylabel('Relative L2 gradient error vs Baseline')
    ax.set_title(f'{args.scene.title()} gradient validation')
    ax.legend(frameon=False)
    ax.text(.01,.02,'Error bars: sample SD across the 5 selected views; each view averages 3 processes.',transform=ax.transAxes,fontsize=8)
    style(ax); save(fig,out,'gradient_error')

if __name__=='__main__': main()
