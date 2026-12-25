#!/usr/bin/env python3
"""Make a matched Ground Truth/render plate for the two evaluated scenes."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

METHODS=['baseline','sw_b','sw_s']
LABELS={'baseline':'Baseline','sw_b':'SW-B','sw_s':'SW-S'}
COLORS={'baseline':'#333333','sw_b':'#E68613','sw_s':'#4477AA'}

def read_manifest(path):
    with path.open(newline='') as f: rows=list(csv.DictReader(f))
    row=next(r for r in rows if int(r['view_index'])==0)
    return int(row['view_index']),row['view_name']
def locate(folder,view_index,view_name):
    # render.py names files by their stable list index (00000.png, ...), while
    # the source camera name remains in the fixed-benchmark view manifest.
    indexed=folder/f'{view_index:05d}.png'
    if indexed.exists(): return indexed
    name=view_name
    for ext in ('.png','.jpg','.jpeg'):
        p=folder/(name+ext)
        if p.exists(): return p
    candidates=list(folder.glob(name+'.*'))
    if candidates:return candidates[0]
    raise FileNotFoundError(f'{name} not found in {folder}')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo-root',type=Path,required=True);args=ap.parse_args()
    root=args.repo_root.resolve();stage=root/'reproduction/stage2';figdir=stage/'figures';figdir.mkdir(parents=True,exist_ok=True)
    scenes=[('playroom','output/playroom/baseline','playroom'),('drjohnson','output/drjohnson/stage2/baseline','drjohnson')]
    fig,axs=plt.subplots(2,4,figsize=(14,5.8))
    for row,(scene,_,manifest_name) in enumerate(scenes):
        view_index,view_name=read_manifest(stage/f'results/{scene}_threshold_views.csv')
        for col,method in enumerate(['gt']+METHODS):
            if method=='gt':
                model=root/('output/playroom/baseline' if scene=='playroom' else 'output/drjohnson/stage2/baseline')
                folder=model/'test/ours_7000/gt'; title='Ground Truth'
            else:
                model=root/(f'output/playroom/{method}' if scene=='playroom' else f'output/drjohnson/stage2/{method}')
                folder=model/'test/ours_7000/renders'; title=LABELS[method]
            im=Image.open(locate(folder,view_index,view_name)).convert('RGB')
            axs[row,col].imshow(im);axs[row,col].set_title(title,color=COLORS.get(method,'#222'),fontsize=10)
            axs[row,col].axis('off')
            if col==0: axs[row,col].text(-.02,.5,scene.title(),transform=axs[row,col].transAxes,rotation=90,ha='right',va='center',fontsize=11,weight='bold')
    fig.suptitle('Matched test views: Ground Truth and ARC-SW reconstructions',fontsize=13,y=.99)
    fig.tight_layout(rect=[.025,0,1,.94])
    fig.savefig(figdir/'render_comparison.png',dpi=320,bbox_inches='tight')
    fig.savefig(figdir/'render_comparison.pdf',bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {figdir}/render_comparison.png and .pdf')
if __name__=='__main__':main()
