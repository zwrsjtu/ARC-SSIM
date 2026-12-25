#!/usr/bin/env python3
"""Separate-run PyTorch profiler for backward rasterization CUDA kernels."""
import argparse
import csv
import runpy
import sys
from pathlib import Path

parser = argparse.ArgumentParser(add_help=True)
parser.add_argument("--profile-csv", type=Path, required=True)
parser.add_argument("--trace-dir", type=Path, required=True)
parser.add_argument("--warmup-backwards", type=int, default=10)
parser.add_argument("--profile-backwards", type=int, default=10)
args, train_args = parser.parse_known_args()
if train_args and train_args[0] == "--":
    train_args = train_args[1:]
if not train_args:
    parser.error("pass the normal train.py options after the profiler options")

import torch
from torch.profiler import ProfilerActivity, profile

args.profile_csv.parent.mkdir(parents=True, exist_ok=True)
args.trace_dir.mkdir(parents=True, exist_ok=True)
with args.profile_csv.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["backward_sample", "kernel_name", "kernel_time_us", "cpu_time_us"])

orig_backward = torch.Tensor.backward
state = {"calls": 0, "samples": 0, "trace_saved": False}


def measured_backward(tensor, *backward_args, **backward_kwargs):
    state["calls"] += 1
    if state["calls"] <= args.warmup_backwards or state["samples"] >= args.profile_backwards:
        return orig_backward(tensor, *backward_args, **backward_kwargs)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=False, profile_memory=False, with_stack=False) as prof:
        result = orig_backward(tensor, *backward_args, **backward_kwargs)
        torch.cuda.synchronize()
    state["samples"] += 1
    rows = []
    for event in prof.events():
        name = str(getattr(event, "name", ""))
        if "renderCUDABW" not in name:
            continue
        device_us = getattr(event, "self_device_time_total", None)
        if device_us is None:
            device_us = getattr(event, "device_time_total", None)
        if device_us is None:
            device_us = getattr(event, "cuda_time_total", 0.0)
        cpu_us = getattr(event, "self_cpu_time_total", 0.0)
        try:
            device_us = float(device_us or 0.0)
            cpu_us = float(cpu_us or 0.0)
        except (TypeError, ValueError):
            continue
        if device_us > 0:
            rows.append([state["samples"], name, f"{device_us:.6f}", f"{cpu_us:.6f}"])
    with args.profile_csv.open("a", newline="") as f:
        csv.writer(f).writerows(rows)
    if not state["trace_saved"]:
        prof.export_chrome_trace(str(args.trace_dir / "first_profiled_backward.json"))
        state["trace_saved"] = True
    print(f"[PROFILER] backward={state['calls']} sample={state['samples']} raster_backward_kernels={len(rows)}")
    return result


torch.Tensor.backward = measured_backward
train_path = Path(__file__).resolve().parents[2] / "train.py"
sys.path.insert(0, str(train_path.parent))
sys.argv = [str(train_path), *train_args]
runpy.run_path(str(train_path), run_name="__main__")
if state["samples"] != args.profile_backwards:
    raise SystemExit(f"captured {state['samples']} profiled backwards, expected {args.profile_backwards}")
