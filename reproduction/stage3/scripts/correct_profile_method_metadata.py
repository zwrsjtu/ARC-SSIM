#!/usr/bin/env python3
"""Correct an output-label bug using preserved launch logs; numeric values untouched."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
RESULTS=ROOT/'reproduction/stage3/results'
FILES=['ssim_bottleneck_baseline_fixed.csv','drjohnson_kernel_baseline_eval_retry.csv']
for name in FILES:
    path=RESULTS/name
    rows=[]
    with path.open(newline='') as f:
        reader=csv.DictReader(f); fields=reader.fieldnames
        if 'method' not in fields: raise ValueError(f'No method column in {path}')
        for row in reader:
            if row['method']=='sw_b_torch_ssim': row['method']='baseline_torch_ssim'
            rows.append(row)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    tmp.replace(path)
    print(f'Corrected method metadata only: {path}')

note=RESULTS/'profile_metadata_corrections.md'
if note.exists(): raise FileExistsError(note)
note.write_text('''# Profile CSV metadata correction\n\n`ssim_bottleneck.py` initially emitted the constant method label `sw_b_torch_ssim` for every ARC mode. The CSV `method` field was corrected to `baseline_torch_ssim` in `ssim_bottleneck_baseline_fixed.csv` and `drjohnson_kernel_baseline_eval_retry.csv`. Their raw sample CSVs do not carry a method field. Preserved launch logs show `ARC mode=0`; the corresponding profiler kernel names are `renderCUDABW_original`. Only the descriptive `method` field changed. All measured numeric fields, raw samples, and profiler CSVs remain unchanged.\n''')
print(f'Wrote {note}')
