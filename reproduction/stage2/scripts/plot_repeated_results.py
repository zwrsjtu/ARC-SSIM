#!/usr/bin/env python3
"""Plot 3-run Playroom means and sample SD from repeated_runs_summary.csv."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
METHODS=['baseline','sw_b','sw_s']
LABELS={'baseline':'Baseline','sw_b':'SW-B','sw_s':'SW-S'}
COLORS={'baseline':'#333333','sw_b':'#E68613','sw_s':'#4477AA'}
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def val(d,method,metric,key):
 r=next(x for x in d if x['method']==method and x['metric']==metric)
 try:return float(r[key])
 except:return 0.0
def save(fig,out,name):
 fig.tight_layout();fig.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight');fig.savefig(out/f'{name}.pdf',bbox_inches='tight');plt.close(fig)
def bars(out,data,metric,title,ylabel,name):
 means=[val(data,m,metric,'mean') for m in METHODS]
 sd=[val(data,m,metric,'sample_sd_between_runs') for m in METHODS]
 fig,ax=plt.subplots(figsize=(6.8,4.5))
 rect=ax.bar([LABELS[m] for m in METHODS],means,color=[COLORS[m] for m in METHODS],width=.62)
 ax.errorbar(range(3),means,yerr=sd,fmt='none',ecolor='#222222',capsize=4,linewidth=1.3)
 ax.bar_label(rect,fmt='%.3g',padding=4,fontsize=9)
 ax.set_title(title);ax.set_ylabel(ylabel);ax.grid(axis='y',color='#d7d7d7',linewidth=.6);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
 save(fig,out,name)
def speed(out,data,metric,title,name):
 vals=[val(data,m,metric,'mean') for m in METHODS]
 fig,ax=plt.subplots(figsize=(6.8,4.5)); rect=ax.bar([LABELS[m] for m in METHODS],vals,color=[COLORS[m] for m in METHODS],width=.62)
 ax.axhline(1,color='#333',linestyle=':',linewidth=1.2);ax.bar_label(rect,fmt='%.3g×',padding=4,fontsize=9)
 ax.set_title(title);ax.set_ylabel('Speedup (×)');ax.grid(axis='y',color='#d7d7d7',linewidth=.6);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
 save(fig,out,name)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage-root',type=Path,required=True);args=ap.parse_args()
 root=args.stage_root.resolve(); out=root/'figures';out.mkdir(parents=True,exist_ok=True);data=read(root/'results/repeated_runs_summary.csv')
 bars(out,data,'training_time_s','Playroom end-to-end training time (3 runs)','Time (s)','repeated_e2e_time')
 speed(out,data,'end_to_end_speedup_vs_baseline','Playroom end-to-end speedup','repeated_e2e_speedup')
 bars(out,data,'training_loop_time_s','Playroom training-loop wall time (3 runs)','Time (s)','repeated_training_loop_time')
 bars(out,data,'iteration_time_cuda_event_ms_mean','CUDA Event iteration interval (3 runs)','Time (ms)','repeated_cuda_event_time')
 bars(out,data,'fixed_state_full_backward_cuda_event_ms','Fixed-state full backward time (3 checkpoint runs)','Time (ms)','repeated_fixed_backward_time')
 speed(out,data,'fixed_state_full_backward_speedup_vs_baseline','Fixed-state full backward speedup','repeated_fixed_backward_speedup')
 bars(out,data,'backward_rasterization_kernel_time_ms','Backward Rasterization kernel time (3 checkpoint runs)','Time (ms)','repeated_backward_kernel_time')
 speed(out,data,'backward_rasterization_kernel_speedup_vs_baseline','Backward Rasterization kernel speedup (3 checkpoint runs)','repeated_backward_kernel_speedup')
 bars(out,data,'peak_gpu_memory_mb','Sampled peak GPU memory (3 runs)','Memory (MiB)','repeated_peak_memory')
 bars(out,data,'iterations_per_second_loop','Training-loop throughput (3 runs)','Iterations/s','repeated_iterations_per_second')
 metrics=[('PSNR','PSNR (dB)'),('SSIM','SSIM'),('LPIPS','LPIPS')]
 fig,axs=plt.subplots(1,3,figsize=(11.4,4.0))
 for ax,(metric,label) in zip(axs,metrics):
  means=[val(data,m,metric,'mean') for m in METHODS]; sds=[val(data,m,metric,'sample_sd_between_runs') for m in METHODS]
  rect=ax.bar([LABELS[m] for m in METHODS],means,color=[COLORS[m] for m in METHODS],width=.62)
  ax.errorbar(range(3),means,yerr=sds,fmt='none',ecolor='#222',capsize=3,linewidth=1.2)
  ax.bar_label(rect,fmt='%.4g',padding=3,fontsize=8);ax.set_title(label);ax.set_ylabel(label);ax.grid(axis='y',color='#d7d7d7',linewidth=.6);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
 fig.suptitle('Playroom reconstruction quality (error bars: sample SD across runs)')
 save(fig,out,'repeated_quality')
if __name__=='__main__':main()
