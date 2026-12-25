# Phase 0: SSIM Bottleneck Analysis

## Workload and measurement scope

The existing Playroom SW-B checkpoint at iteration 7,000 was loaded without changing the Gaussian parameters. Five fixed test cameras were selected at indices 0, 7, 14, 21, and 28 (`DSC05572`, `DSC05628`, `DSC05686`, `DSC05747`, `DSC05805`) at 1264×832. Each CUDA Event metric used 20 warm-ups and 50 measured calls per camera. Kernel profiler captures were separate and were not used as Event measurements. The model and image inputs were held fixed. The training-like interval includes render, L1 and SSIM loss, complete autograd backward, and Adam step; it excludes densification, periodic evaluation, model save, and Python logging.

Configuration: `BW_IMPLEMENTATION=1`, `BALANCE_THRESHOLD=8`, RTX 3080 Ti, PyTorch 2.1.1, CUDA 12.1. The corrected run builds the SSIM or rasterizer backward graph before recording the start event, so `original_ssim_backward` and `backward_rasterizer_event_upstream_ones` exclude their corresponding forward pass.

## Audited measurements

Means and sample standard deviations below summarize the five camera-level means. The SD is camera-to-camera spread, not a repeated-process SD or iteration-level SD. Fifty within-camera samples are retained for each metric.

| Component | Mean (ms) | SD across camera means (ms) | Measurement scope |
|---|---:|---:|---|
| Forward Rasterization | 5.076 | 0.722 | CUDA Event around `render(...)` |
| L1 forward | 0.134 | 0.0004 | CUDA Event around `l1_loss` |
| Original SSIM forward | 3.761 | 0.096 | CUDA Event around original 3DGS `ssim` |
| Original SSIM backward only | 2.993 | 0.038 | Graph built before Event; backward only |
| Rasterizer backward Event | 8.295 | 1.099 | Backward only through render graph with all-ones image gradient |
| Target SW-B kernel | 5.424 | 0.354 | Profiler self CUDA time for `renderCUDABW_butterfly`; separate audited capture |
| Adam optimizer step | 8.598 | 0.014 | CUDA Event around `optimizer.step()` |
| Training-like full interval | 28.982 | 1.836 | Render + loss + backward + Adam; no densification/eval/save |

SSIM forward plus backward is 6.754 ms, or **23.3%** of the measured training-like interval. The separate component measurements are an estimate rather than a per-iteration decomposition. The 8.295 ms complete renderer backward Event and 5.424 ms target-kernel profiler time cover different scopes and must not be interchanged. An earlier profiler capture measured 5.335 ± 0.403 ms; the audited capture is used by the aggregate analysis and is retained in `results/ssim_bottleneck_audited_profiler.csv`.

The previous, uncorrected first run included SSIM forward in its metric labelled “backward” and reported 36.7%. That figure is withdrawn. Its original CSV and log are preserved. The audited data in `results/ssim_bottleneck_audited.csv` and `results/ssim_bottleneck_audited_raw.csv` supersede it. The second script audit also corrected the backward-rasterizer scope.

The fixed-input SSIM microbenchmark at the same resolution measured torch SSIM forward+backward at 6.711 ms and Fused SSIM at 0.616 ms, a 10.90× local speedup across three independent processes. As a clearly labelled Amdahl estimate, substituting this local ratio and `f_ssim=0.233` into the measured training-like interval gives about 1.27× theoretical speedup if all other work remains unchanged. This is not a full-training result.

## Decision

SSIM has enough measured weight to justify continued evaluation. The fixed-input microbenchmark confirms a sizeable operator-level opportunity. End-to-end training and quality measurements are still needed because other training work, asynchronous launches, and small floating-point differences determine the realized gain.

## Artifacts

- Initial, superseded measurements: `results/ssim_bottleneck.csv`, `results/ssim_bottleneck_raw.csv`, `results/ssim_bottleneck_profiler.csv`.
- Audited measurements: `results/ssim_bottleneck_audited.csv`, `results/ssim_bottleneck_audited_raw.csv`, `results/ssim_bottleneck_audited_profiler.csv`.
- Logs: `logs/ssim_bottleneck.log`, `logs/ssim_bottleneck_audited.log`, and before/after GPU snapshots.
- Code: `scripts/ssim_bottleneck.py`, `scripts/run_ssim_bottleneck.sh`, `scripts/run_ssim_bottleneck_audited.sh`.
