#!/usr/bin/env python3
"""Collect measured training, profiler and official metric outputs into CSV tables."""
import argparse
import csv
import json
import math
import re
import subprocess
from pathlib import Path

METHODS = [("baseline", 0), ("sw_b", 1), ("sw_s", 2)]
BENCH_FIELDS = [
    "scene", "method", "gpu", "threshold", "iterations", "run_id",
    "resolution", "training_time_s", "training_loop_wall_s", "iteration_time_ms",
    "backward_kernel_time_ms", "backward_kernel_time_sd_ms", "backward_kernel_samples",
    "peak_vram_mb", "gaussian_count", "speedup",
    "backward_speedup", "gpu_utilization_pct", "mean_iter_cuda_event_ms", "training_compute_time_s",
    "final_training_loss",
]
QUALITY_FIELDS = ["scene", "method", "run_id", "test_views", "gaussian_count", "PSNR", "SSIM", "LPIPS"]


def get_scalar_summary(model: Path):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        acc = EventAccumulator(str(model), size_guidance={"scalars": 0})
        acc.Reload()
        tags = acc.Tags().get("scalars", [])
        def values(tag):
            return [x.value for x in acc.Scalars(tag)] if tag in tags else []
        times = values("iter_time")
        losses = values("train_loss_patches/total_loss")
        return (sum(times) / len(times) if times else None,
                sum(times) / 1000.0 if times else None,
                losses[-1] if losses else None)
    except Exception:
        return None, None, None


def ply_vertex_count(path: Path):
    try:
        with path.open("rb") as f:
            for raw in f:
                line = raw.decode("ascii", "replace").strip()
                if line.startswith("element vertex "):
                    return int(line.split()[-1])
                if line == "end_header":
                    break
    except (OSError, ValueError):
        pass
    return None


def read_gpu_samples(path: Path):
    utils, memories = [], []
    if not path.exists():
        return None, None
    for line in path.read_text(errors="replace").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            util, memory = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if 0 <= util <= 100 and memory >= 0:
            utils.append(util)
            memories.append(memory)
    return (sum(utils) / len(utils) if utils else None,
            max(memories) if memories else None)


def profile_stats(path: Path):
    if not path.exists():
        return None, None, 0
    times = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if "renderCUDABW" not in row.get("kernel_name", ""):
                continue
            try:
                value = float(row.get("kernel_time_us", ""))
                if math.isfinite(value) and value > 0:
                    times.append(value / 1000.0)
            except ValueError:
                continue
    if not times:
        return None, None, 0
    sd = (sum((x - sum(times) / len(times)) ** 2 for x in times) / (len(times) - 1)) ** 0.5 if len(times) > 1 else None
    return sum(times) / len(times), sd, len(times)


def tqdm_elapsed_seconds(path: Path, iterations: int):
    """Read tqdm's loop elapsed time from the final progress-bar line."""
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    matches = re.findall(rf"{iterations}/{iterations} \[([0-9:]+)<", text)
    if not matches:
        return None
    parts = [int(part) for part in matches[-1].split(":")]
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + part
    return float(seconds)


def as_csv(value, digits=6):
    if value is None or not math.isfinite(float(value)):
        return "NA"
    return f"{float(value):.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=7000)
    parser.add_argument("--threshold", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    repro = root / "reproduction"
    out_models = root / "output" / "playroom"
    bench_rows, quality_rows = [], []
    wall_by_method = {}
    gpu_name = "NA"
    try:
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).splitlines()[0].strip()
    except Exception:
        pass

    for method, mode in METHODS:
        model = out_models / method
        point_cloud = model / "point_cloud" / f"iteration_{args.iterations}" / "point_cloud.ply"
        if not point_cloud.is_file():
            continue
        run_cfg = {}
        try:
            for line in (model / "reproduction_run.txt").read_text().splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    run_cfg[k] = v
        except OSError:
            pass
        wall = None
        wall_file = repro / "logs" / f"wall_{method}.txt"
        try:
            wall = float(wall_file.read_text().strip().splitlines()[-1])
        except (OSError, ValueError, IndexError):
            pass
        if wall and wall > 0:
            wall_by_method[method] = wall
        mean_event, compute_s, final_loss = get_scalar_summary(model)
        loop_wall = tqdm_elapsed_seconds(
            repro / "logs" / f"train_{method}.log", args.iterations
        )
        util, peak_mem = read_gpu_samples(repro / "logs" / f"gpu_{method}.csv")
        try:
            count = ply_vertex_count(point_cloud)
        except Exception:
            count = None
        kernel, kernel_sd, kernel_samples = profile_stats(
            repro / "results" / f"profile_backward_{method}_{args.iterations}.csv"
        )
        training_s = wall
        base = wall_by_method.get("baseline")
        speedup = base / training_s if base and training_s else None
        bench_rows.append({
            "scene": "playroom", "method": method, "gpu": gpu_name,
            "threshold": args.threshold, "iterations": args.iterations,
            "run_id": run_cfg.get("run_id", "r1"),
            "resolution": run_cfg.get("resolution", "1264x832"),
            "training_time_s": as_csv(training_s),
            "training_loop_wall_s": as_csv(loop_wall),
            "iteration_time_ms": as_csv(training_s * 1000 / args.iterations if training_s else None),
            "backward_kernel_time_ms": as_csv(kernel),
            "backward_kernel_time_sd_ms": as_csv(kernel_sd),
            "backward_kernel_samples": kernel_samples if kernel_samples else "NA",
            "peak_vram_mb": as_csv(peak_mem), "gaussian_count": count if count is not None else "NA",
            "speedup": as_csv(speedup), "gpu_utilization_pct": as_csv(util),
            "mean_iter_cuda_event_ms": as_csv(mean_event),
            "training_compute_time_s": as_csv(compute_s),
            "final_training_loss": as_csv(final_loss),
        })
        metrics_path = model / "results.json"
        if metrics_path.is_file():
            try:
                data = json.loads(metrics_path.read_text())
                method_key = f"ours_{args.iterations}"
                block = data.get(method_key, data.get("test", {}).get(method_key, {}))
                renders = model / "test" / f"ours_{args.iterations}" / "renders"
                views = len(list(renders.glob("*.png")))
                quality_rows.append({
                    "scene": "playroom", "method": method,
                    "run_id": run_cfg.get("run_id", "r1"), "test_views": views,
                    "gaussian_count": count if count is not None else "NA",
                    "PSNR": block.get("PSNR", "NA"), "SSIM": block.get("SSIM", "NA"),
                    "LPIPS": block.get("LPIPS", "NA"),
                })
            except Exception as e:
                print(f"Could not parse {metrics_path}: {e}")

    baseline_kernel = next(
        (float(row["backward_kernel_time_ms"]) for row in bench_rows
         if row["method"] == "baseline" and row["backward_kernel_time_ms"] != "NA"),
        None,
    )
    for row in bench_rows:
        current = row["backward_kernel_time_ms"]
        row["backward_speedup"] = as_csv(
            baseline_kernel / float(current)
            if baseline_kernel and current != "NA" and float(current) > 0 else None
        )

    results = repro / "results"
    results.mkdir(parents=True, exist_ok=True)
    for name, fields, rows in [("benchmark.csv", BENCH_FIELDS, bench_rows),
                               ("quality_metrics.csv", QUALITY_FIELDS, quality_rows)]:
        dest = results / name
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(dest)
        print(f"Wrote {len(rows)} rows: {dest}")


if __name__ == "__main__":
    main()
