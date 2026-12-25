# Final extension command record

## Controlled 30k setup

- Scene: Deep Blending Playroom, original 1264×832 images.
- Seed: 0 (the original `safe_state()` seeds Python, NumPy and PyTorch).
- Threshold: 8.
- `--eval --data_device cpu`.
- 30,000 training iterations, from scratch for each method.
- Tests and point-cloud saves at 7,000, 15,000 and 30,000. The training code's existing `args.save_iterations.append(args.iterations)` adds the final 30,000 checkpoint.
- Coarse stage timing every 5,000 iterations.
- Method conditions: `baseline` = `BW_IMPLEMENTATION=0`, Torch SSIM; `arc` = `BW_IMPLEMENTATION=1`, Torch SSIM; `combined` = `BW_IMPLEMENTATION=1`, Fused SSIM.

## Original 3DGS schedule preserved

Values are from the checked `arguments/__init__.py` and `train.py`, not newly tuned:

- SH degree: 3; active degree increases every 1,000 steps.
- Position LR: exponential schedule from 0.00016 to 0.0000016, delay multiplier 0.01, max steps 30,000.
- Densification starts after iteration 500; every 100 iterations; stops at iteration 15,000 (exclusive), gradient threshold 0.0002 and `percent_dense=0.01`.
- Opacity reset interval: 3,000 iterations, within the original densification block.
- Adam: original parameter groups/configuration, `eps=1e-15`; no optimizer backend change.
- Loss: original `(1-lambda_dssim)*L1 + lambda_dssim*(1-SSIM)`; Torch vs Fused SSIM is the intended difference between the conditions.

## Exact command template

The runner expands the following command once per method, using a new model directory:

```bash
BW_IMPLEMENTATION=<0|1> BALANCE_THRESHOLD=8 python train.py \
  -s "$PLAYROOM_PATH" -m "$MODEL_PATH" \
  --iterations 30000 \
  --test_iterations 7000 15000 30000 \
  --save_iterations 7000 15000 \
  --stage_timing_interval 5000 \
  --eval --data_device cpu --ssim_backend <torch|fused> --quiet
```

Run command, start/end GPU snapshots, sampled telemetry and wall-time sidecars are retained under the ignored output `logs/` directory. Rendering uses `render.py --iteration {7000,15000,30000} --skip_train`; official quality uses `metrics.py` on those same saved test render sets.

## Executed orchestration commands

The three methods were run sequentially in the existing environment:

```bash
conda run --no-capture-output -p /root/autodl-tmp/arc_repro /bin/bash -c '
  export CUDA_HOME=/root/autodl-tmp/arc_repro
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib:$LD_LIBRARY_PATH"
  export PLAYROOM_PATH=/root/autodl-tmp/datasets/tandt_db/db/playroom
  bash reproduction/final_extension/scripts/run_playroom_30k.sh
'
```

The official render and metric pass used:

```bash
conda run --no-capture-output -p /root/autodl-tmp/arc_repro /bin/bash -c '
  export CUDA_HOME=/root/autodl-tmp/arc_repro
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib:$LD_LIBRARY_PATH"
  export PLAYROOM_PATH=/root/autodl-tmp/datasets/tandt_db/db/playroom
  bash reproduction/final_extension/scripts/evaluate_playroom_30k.sh
'
```

CPU-only output was regenerated with `CUDA_VISIBLE_DEVICES=''` and `aggregate_long_training.py --overwrite`; image selection was run with `collect_final_images.py`. The evaluator's combined render+metrics wall was 740.376939330 s.
