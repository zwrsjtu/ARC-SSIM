#!/usr/bin/env python3
"""Collect DrJohnson training/evaluation and common-state profile results."""
import argparse, csv, json, os, re
from pathlib import Path
from statistics import mean, stdev
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

METHODS={'baseline':0,'sw_b':1,'sw_s':2}
LABELS={'baseline':'Baseline','sw_b':'SW-B','sw_s':'SW-S'}

def rows(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))
def ply_count(path):
    with path.open('rb') as f:
        for line in f:
            if line.startswith(b'element vertex '): return int(line.split()[-1])
            if line.strip()==b'end_header': break
    return None
def loop_s(path):
    text=path.read_text(errors='replace')
    hits=re.findall(r'7000/7000 \[([0-9:]+)<',text)
    if not hits: return None
    n=0
    for x in hits[-1].split(':'): n=60*n+int(x)
    return n
def gpu_stats(path):
    mem=[];util=[]
    for line in path.read_text(errors='replace').splitlines():
        p=[x.strip() for x in line.split(',')]
        try:
            if len(p)>=8:
                mem.append(float(p[5]));util.append(float(p[7]))
        except ValueError: pass
    return (max(mem) if mem else None,mean(util) if util else None)
def metric(path,key):
    d=json.loads(path.read_text())
    v=d.get('ours_7000',d.get('test',{}).get('ours_7000',{}))
    return float(v[key])
def metric_sd(path,key):
    p=path.with_name('per_view.json')
    d=json.loads(p.read_text())
    v=d.get('ours_7000',d.get('test',{}).get('ours_7000',{})).get(key,{})
    vals=[float(x) for x in v.values()]
    return stdev(vals) if len(vals)>1 else None
def final_loss(model):
    acc=EventAccumulator(str(model),size_guidance={'scalars':0});acc.Reload()
    tag='train_loss_patches/total_loss'
    vals=acc.Scalars(tag) if tag in acc.Tags().get('scalars',[]) else []
    return float(vals[-1].value) if vals else None
def fmt(x): return 'NA' if x is None else f'{x:.9f}'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo-root',type=Path,required=True);args=ap.parse_args()
    root=args.repo_root.resolve(); stage=root/'reproduction/stage2'; log=stage/'logs/cross_scene'
    fixed=rows(stage/'results/cross_scene_fixed_workload.csv')
    fixed_by={r['method']:r for r in fixed}
    training=[]; quality=[]
    resolution='NA'
    scene_path=Path(os.environ.get('DRJOHNSON_PATH','/root/autodl-tmp/datasets/tandt_db/db/drjohnson'))
    sample=next((scene_path/'images').glob('*'))
    with Image.open(sample) as im: resolution=f'{im.width}x{im.height}'
    for method,mode in METHODS.items():
        model=root/f'output/drjohnson/stage2/{method}'
        profile=log/f'train_{method}.log'; wall=float((log/f'wall_{method}.txt').read_text().strip())
        time_loop=loop_s(profile); m,pct=gpu_stats(log/f'gpu_{method}.csv')
        ply=model/'point_cloud/iteration_7000/point_cloud.ply'
        result=model/'results.json'; count=ply_count(ply)
        k=float(fixed_by[method]['backward_kernel_mean_ms'])
        fb=float(fixed_by[method]['full_backward_mean_ms'])
        training.append({'scene':'drjohnson','method':method,'mode':mode,'gpu':'NVIDIA GeForce RTX 3080 Ti',
            'threshold':8,'iterations':7000,'resolution':resolution,'data_device':'cpu','seed':0,
            'training_time_s':fmt(wall),'training_loop_time_s':fmt(time_loop),
            'backward_kernel_time_ms':fmt(k),'backward_kernel_scope':'common baseline PLY, 5 fixed test views, 3 processes; PyTorch Profiler',
            'full_backward_cuda_event_ms':fmt(fb),
            'peak_gpu_memory_mb':fmt(m),'gpu_utilization_mean_pct':fmt(pct),
            'gaussian_count':count,'final_training_loss':fmt(final_loss(model)),
            'e2e_speedup_vs_baseline':'NA','backward_speedup_vs_baseline':'NA',
            'train_log':str(profile),'command_record':str(log/f'command_{method}.txt'),
            'gpu_samples':str(log/f'gpu_{method}.csv')})
        quality.append({'scene':'drjohnson','method':method,
            'PSNR':fmt(metric(result,'PSNR')),'PSNR_test_view_sd':fmt(metric_sd(result,'PSNR')),
            'SSIM':fmt(metric(result,'SSIM')),'SSIM_test_view_sd':fmt(metric_sd(result,'SSIM')),
            'LPIPS':fmt(metric(result,'LPIPS')),'LPIPS_test_view_sd':fmt(metric_sd(result,'LPIPS')),
            'gaussian_count':count,'test_views':len(list((model/'test/ours_7000/renders').glob('*.png'))),
            'results_json':str(result)})
    base_time=float(training[0]['training_time_s']); base_kernel=float(training[0]['backward_kernel_time_ms'])
    for r in training:
        r['e2e_speedup_vs_baseline']=fmt(base_time/float(r['training_time_s']))
        r['backward_speedup_vs_baseline']=fmt(base_kernel/float(r['backward_kernel_time_ms']))
    out=stage/'results/cross_scene_benchmark.csv';out.parent.mkdir(parents=True,exist_ok=True)
    for path,data in ((out,training),(stage/'results/cross_scene_quality.csv',quality)):
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print(f'Wrote {out} and {stage}/results/cross_scene_quality.csv')

if __name__=='__main__':main()
