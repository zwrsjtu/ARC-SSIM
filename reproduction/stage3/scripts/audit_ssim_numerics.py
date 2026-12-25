#!/usr/bin/env python3
"""Audit near-zero-gradient and constant-image SSIM numerical behavior."""
import csv
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.loss_utils import gaussian, l1_loss, ssim as original_ssim
from fused_ssim import fused_ssim

if not torch.cuda.is_available():
    raise SystemExit('CUDA device unavailable')
torch.cuda.set_device(0)
torch.manual_seed(20261221)
results = ROOT / 'reproduction/stage3/results'
edge_path = results / 'ssim_numerical_audit.csv'
fd_path = results / 'ssim_finite_difference_refined.csv'
if edge_path.exists() or fd_path.exists():
    raise FileExistsError('Refusing to overwrite numerical audit output')

rows=[]
# Identical inputs have a mathematically zero SSIM gradient. Relative L2 is
# unstable here, so report both absolute errors and the tiny reference norms.
a = torch.rand((3,19,23),device='cuda')
for backend in ('torch','fused'):
    x=a.clone().detach().requires_grad_(True)
    value=original_ssim(x,a) if backend=='torch' else fused_ssim(x.unsqueeze(0),a.unsqueeze(0),padding='same')
    value.backward()
    if backend=='torch': gt=x.grad.detach().clone()
    else:
        d=(x.grad-gt).abs()
        rows.append({'case':'identical_random_19x23','torch_ssim':f'{float(original_ssim(a,a).item()):.12g}',
            'fused_ssim':f'{float(fused_ssim(a.unsqueeze(0),a.unsqueeze(0),padding="same").item()):.12g}',
            'torch_gradient_l2_norm':f'{float(torch.linalg.vector_norm(gt).item()):.12g}',
            'fused_gradient_l2_norm':f'{float(torch.linalg.vector_norm(x.grad).item()):.12g}',
            'gradient_max_abs_error':f'{float(d.max().item()):.12g}',
            'gradient_mean_abs_error':f'{float(d.mean().item()):.12g}',
            'interpretation':'Near-zero reference gradient; relative L2 and cosine are ill-conditioned.'})

# Constant pair: compare each FP32 method to an FP64 calculation using the
# original normalized Gaussian window and same zero padding/reduction.
a=torch.full((1,3,47,59),.37,device='cuda',dtype=torch.float32)
b=torch.full_like(a,.62)
fp32_t=float(original_ssim(a[0],b[0]).item())
fp32_f=float(fused_ssim(a,b,padding='same').item())
ad=a.double(); bd=b.double(); w=gaussian(11,1.5).to(device='cuda',dtype=torch.float64)
window=(w[:,None]@w[None,:]).view(1,1,11,11).expand(3,1,11,11).contiguous()
mu1=F.conv2d(ad,window,padding=5,groups=3); mu2=F.conv2d(bd,window,padding=5,groups=3)
v1=F.conv2d(ad*ad,window,padding=5,groups=3)-mu1*mu1
v2=F.conv2d(bd*bd,window,padding=5,groups=3)-mu2*mu2
cov=F.conv2d(ad*bd,window,padding=5,groups=3)-mu1*mu2
ref=(((2*mu1*mu2+.0001)*(2*cov+.0009))/((mu1*mu1+mu2*mu2+.0001)*(v1+v2+.0009))).mean().item()
rows.append({'case':'constant_47x59','torch_ssim':f'{fp32_t:.12g}','fused_ssim':f'{fp32_f:.12g}',
    'torch_gradient_l2_norm':'NA','fused_gradient_l2_norm':'NA',
    'gradient_max_abs_error':'NA','gradient_mean_abs_error':'NA',
    'interpretation':f'FP64 reference={ref:.12g}; torch error={abs(fp32_t-ref):.6g}; fused error={abs(fp32_f-ref):.6g}. Original FP32 variance cancellation can be slightly negative; Fused source clamps variances to >=0.'})
with edge_path.open('w',newline='') as f:
    wri=csv.DictWriter(f,fieldnames=list(rows[0])); wri.writeheader(); wri.writerows(rows)

# Central finite differences at epsilon .01 reduce FP32 cancellation versus
# the initial .001 audit. Both backend losses are differentiated on same data.
x0=torch.rand((3,64,71),device='cuda'); y=torch.rand_like(x0)
eps=.01; fd_rows=[]; lam=.2
for c,py,px,loc in [(1,32,35,'interior'),(0,0,0,'boundary')]:
    row={'pixel_channel':c,'pixel_y':py,'pixel_x':px,'location':loc,'epsilon':eps}
    for backend in ('torch','fused'):
        z=x0.clone().detach().requires_grad_(True)
        score=original_ssim(z,y) if backend=='torch' else fused_ssim(z.unsqueeze(0),y.unsqueeze(0),padding='same')
        loss=(1-lam)*l1_loss(z,y)+lam*(1-score)
        loss.backward(); analytic=float(z.grad[c,py,px].item())
        with torch.no_grad():
            plus=x0.clone(); minus=x0.clone(); plus[c,py,px]+=eps; minus[c,py,px]-=eps
            def calc(q):
                s=original_ssim(q,y) if backend=='torch' else fused_ssim(q.unsqueeze(0),y.unsqueeze(0),padding='same')
                return float(((1-lam)*l1_loss(q,y)+lam*(1-s)).item())
            fp,fm=calc(plus),calc(minus)
        numeric=(fp-fm)/(2*eps)
        row[backend+'_analytic']=f'{analytic:.12g}'; row[backend+'_finite_difference']=f'{numeric:.12g}'
        row[backend+'_absolute_error']=f'{abs(analytic-numeric):.12g}'
    fd_rows.append(row)
with fd_path.open('w',newline='') as f:
    wri=csv.DictWriter(f,fieldnames=list(fd_rows[0])); wri.writeheader(); wri.writerows(fd_rows)
print(f'wrote {edge_path} and {fd_path}',flush=True)
for row in rows: print(row,flush=True)
for row in fd_rows: print(row,flush=True)
