# Profile CSV metadata correction

`ssim_bottleneck.py` initially emitted the constant method label `sw_b_torch_ssim` for every ARC mode. The CSV `method` field was corrected to `baseline_torch_ssim` in `ssim_bottleneck_baseline_fixed.csv` and `drjohnson_kernel_baseline_eval_retry.csv`. Their raw sample CSVs do not carry a method field. Preserved launch logs show `ARC mode=0`; the corresponding profiler kernel names are `renderCUDABW_original`. Only the descriptive `method` field changed. All measured numeric fields, raw samples, and profiler CSVs remain unchanged.
