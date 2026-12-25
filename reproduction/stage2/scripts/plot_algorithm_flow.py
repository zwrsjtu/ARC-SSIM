#!/usr/bin/env python3
"""Draw source-faithful Baseline, SW-B and SW-S reduction flow."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
COLORS = {'base': '#444444', 'warp': '#D98200', 'fallback': '#356AA0', 'neutral': '#EEF1F4'}

def box(ax, x, y, w, h, text, color, fs=9):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.035',
                       facecolor=color, edgecolor='#333333', linewidth=0.9)
    ax.add_patch(p)
    ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=fs, wrap=True)

def arrow(ax, x1, y1, x2, y2, label=None):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=10,
                                linewidth=1.0,color='#555555'))
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2+0.025, label, ha='center', va='bottom', fontsize=7.5, color='#444444')

def main():
    fig, axs = plt.subplots(1,3,figsize=(13,5.4))
    titles = ['Baseline (mode 0)', 'SW-B Butterfly (mode 1)', 'SW-S Serialized (mode 2)']
    for ax,title in zip(axs,titles):
        ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off'); ax.set_title(title,fontsize=11,pad=12)
    ax=axs[0]
    box(ax,.16,.75,.68,.12,'Valid pixel / Gaussian contribution',COLORS['neutral'])
    box(ax,.16,.48,.68,.14,'Compute 9 gradient components',COLORS['neutral'])
    box(ax,.16,.18,.68,.15,'Each valid lane issues 9 global atomicAdd operations',COLORS['base'],8.5)
    arrow(ax,.5,.75,.5,.62); arrow(ax,.5,.48,.5,.33)
    ax.text(.5,.07,'No warp aggregation; threshold is unused.',ha='center',fontsize=8,color='#444')

    ax=axs[1]
    box(ax,.08,.79,.84,.12,'All lanes iterate together; skipped lanes keep skip=true',COLORS['neutral'],8.5)
    box(ax,.08,.59,.84,.13,'Compute active_count = popcount(!skip); skipped values become zero',COLORS['neutral'],8.3)
    box(ax,.08,.37,.84,.13,'Full warp has same Gaussian ID AND active_count ≥ threshold?', '#FFF2D6',8.2)
    box(ax,.02,.12,.43,.16,'Yes: five butterfly shuffle stages\n(16, 8, 4, 2, 1); lane 0 emits 9 atomics',COLORS['warp'],8)
    box(ax,.55,.12,.43,.16,'No: every non-skipped lane emits\n9 direct atomics',COLORS['fallback'],8)
    arrow(ax,.5,.79,.5,.72); arrow(ax,.5,.59,.5,.50); arrow(ax,.36,.37,.24,.28,'Yes'); arrow(ax,.64,.37,.76,.28,'No')
    ax.text(.5,.035,'SW-B has an extra full-warp address-match condition.',ha='center',fontsize=7.6,color='#444')

    ax=axs[2]
    box(ax,.08,.79,.84,.12,'Valid lanes only (earlier continue checks remove inactive lanes)',COLORS['neutral'],8.2)
    box(ax,.08,.59,.84,.13,'same_count = popcount(match_any(active_mask, Gaussian ID))',COLORS['neutral'],8.0)
    box(ax,.08,.37,.84,.13,'same_count ≥ threshold?', '#FFF2D6')
    box(ax,.02,.12,.43,.16,'Yes: lowest matching lane serially shuffles\nand accumulates peers; leader emits 9 atomics',COLORS['warp'],7.7)
    box(ax,.55,.12,.43,.16,'No: every valid matching lane emits\n9 direct atomics',COLORS['fallback'],8)
    arrow(ax,.5,.79,.5,.72); arrow(ax,.5,.59,.5,.50); arrow(ax,.36,.37,.24,.28,'Yes'); arrow(ax,.64,.37,.76,.28,'No')
    ax.text(.5,.035,'SW-S counts matching active lanes; aggregation is serial per peer.',ha='center',fontsize=7.4,color='#444')
    fig.suptitle('Source-level backward reduction paths (DISTWAR rasterizer commit)',fontsize=13,y=1.01)
    fig.tight_layout()
    fig.savefig(OUT/'reduction_flow.png',dpi=320,bbox_inches='tight')
    fig.savefig(OUT/'reduction_flow.pdf',bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__': main()
