# Final extension data dictionary

All records refer to Playroom, seed 0, 30,000 iterations, 1264×832 unless the file says otherwise. There is one independent training run per method, so these files do not contain run-to-run standard deviations.

| File | Row scope | Important fields and units |
|---|---|---|
| `results/long_training_runs.csv` | One row per completed method | `e2e_training_time_s` includes process startup, in-training evaluations and checkpoint saves; `training_loop_time_s` is loop wall time; `cuda_event_iteration_mean_ms` is render+loss+backward before optimizer; `peak_sampled_vram_mib` is 1-second nvidia-smi sampling; `final_training_loss` and `final_l1_loss` are iteration-30000 TensorBoard scalars; `final_training_loss_ema` is the coarse interval EMA; quality fields average 29 test views. `run_to_run_sd=NA` because n=1. |
| `results/long_training_summary.csv` | One row per method | Same measured values plus speedups computed from this same 30k batch. `e2e_training_time_sample_sd_s=NA (one run)`. |
| `results/long_training_intervals.csv` | Six 5k intervals per method | `interval_wall_s` and cumulative loop wall are seconds; Event mean/SD are milliseconds; Event sample SD is across iterations within that interval; `gaussian_count` is the interval-end number; loss is logged EMA. |
| `results/long_training_iteration_timing.csv` | One row per training iteration, 90,000 rows | CUDA Event duration in milliseconds from iteration start through full loss backward, ending before optimizer and densification. |
| `results/long_training_quality.csv` | Method × 7k/15k/30k | Mean PSNR, SSIM and LPIPS over the official 29 test cameras. Archived time is the last tqdm refresh at that step: 7k/15k include that step's evaluation and save, while 30k closes before the final evaluation. These display-resolution seconds do not share one evaluation boundary. |
| `results/long_training_per_view_quality.csv` | Method × checkpoint × camera, 261 rows | Official per-camera PSNR, SSIM and LPIPS from `metrics.py`. |
| `results/time_to_quality.csv` | Same nine method/checkpoint observations | Retains the same archived tqdm times and mixed evaluation boundaries as `long_training_quality.csv`; not a uniform wall-to-quality measurement or threshold crossing estimate. |
| `results/training_scalars.csv` | Exported scalar events from TensorBoard | `method`, tag, iteration, host `wall_time_epoch_s`, and scalar value. Includes L1/total loss each step and available evaluation/point-count scalars. |
| `results/configs/*_cfg_args.txt` | One original training configuration per method | Captured `cfg_args` emitted by the training process; documents actual dataset path and CLI configuration. |
| `images/playroom_30k/image_manifest.csv` | 12 copied PNGs: 3 cameras × GT/Baseline/ARC/combined | `camera_id`, method, iteration, resolution, original server path, package-relative path, SHA-256 and per-view quality. PNG bytes are unchanged. |
| `logs/*_gpu.csv` | One-second nvidia-smi samples | Fields follow the query order documented by `run_long_one.sh` or `evaluate_playroom_30k.sh`; training/evaluation telemetry is kept separate. |

`NA` means not measured or not statistically defined. The 1-second VRAM samples can miss shorter transient peaks. GPU hardware counters were not collected in this extension.

For the consistent checkpoint-time reference in the final course report §8.2, select `train_loss_patches/total_loss` from `training_scalars.csv` and subtract each method's step-1 `wall_time_epoch_s` from its 7k/15k/30k value. Those scalars are logged before the current evaluation. The difference includes earlier evaluations and excludes startup, the beginning of step 1 and the current evaluation. The archived tqdm columns remain unchanged; see [the timing explanation](final_extension_report.md#5-重建质量和-time-to-quality-观察点).
