#!/usr/bin/env python3
"""Aggregate completed Playroom 30k runs with CPU-only CSV/JSON/TensorBoard parsing."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import statistics
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


METHODS = ("baseline", "arc", "combined")
EVAL_STEPS = (7000, 15000, 30000)
STEPS = range(1, 30001)
TRAIN_TAGS = ("train_loss_patches/total_loss", "train_loss_patches/l1_loss", "iter_time")
TEST_TAGS = ("total_points", "test/loss_viewpoint - psnr", "test/loss_viewpoint - l1_loss")
METRICS = ("PSNR", "SSIM", "LPIPS")


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict], fields: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = fields or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def require_file(path: Path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty input: {path}")


def ply_vertices(path: Path) -> int:
    require_file(path)
    with path.open("rb") as f:
        for line in f:
            if line.startswith(b"element vertex "):
                count = int(line.split()[-1])
                if count > 0:
                    return count
                break
            if line.strip() == b"end_header":
                break
    raise ValueError(f"Missing positive vertex count: {path}")


def number(value, field, *, allow_zero=False):
    try:
        x = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid {field}: {value!r}") from None
    if not math.isfinite(x) or x < 0 or (not allow_zero and x == 0):
        raise ValueError(f"Invalid {field}: {value!r}")
    return x


def read_wall(path: Path) -> tuple[float, str]:
    text = path.read_text()
    codes = re.findall(r"^train_exit_code=(.*)$", text, re.M)
    if codes != ["0"]:
        raise ValueError(f"Missing or unsuccessful train_exit_code: {path}")
    times = re.findall(r"^e2e_training_wall_s=(.*)$", text, re.M)
    if len(times) != 1:
        raise ValueError(f"Expected one e2e_training_wall_s: {path}")
    return number(times[0], path), codes[0]


def read_timing(model: Path):
    summaries = read_rows(model / "training_loop_summary.csv")
    if len(summaries) != 1 or summaries[0].get("iterations") != str(len(STEPS)):
        raise ValueError(f"Invalid training_loop_summary.csv: {model}")
    summary = summaries[0]
    for field in ("training_loop_wall_s", "mean_cuda_event_iteration_ms"):
        number(summary.get(field), field)

    timing = read_rows(model / "training_timing.csv")
    if len(timing) != len(STEPS):
        raise ValueError(f"Expected {len(STEPS)} timing rows: {model}")
    for i, row in zip(STEPS, timing):
        if row.get("iteration") != str(i):
            raise ValueError(f"Expected timing iteration {i}: {model}")
        number(row.get("cuda_event_render_loss_backward_ms"), f"latency at iteration {i}")

    stages = read_rows(model / "training_stage_timing.csv")
    if len(stages) != 6:
        raise ValueError(f"Expected six 5k intervals: {model}")
    for end, row in zip(range(5000, 30001, 5000), stages):
        if (row.get("iteration_start"), row.get("iteration_end")) != (str(end - 4999), str(end)):
            raise ValueError(f"Invalid interval ending at {end}: {model}")
        for field in ("interval_wall_s", "cumulative_training_loop_wall_s",
                      "cuda_event_render_loss_backward_mean_ms", "gaussian_count"):
            number(row.get(field), field)
        for field in ("cuda_event_render_loss_backward_sample_sd_ms", "training_loss_ema"):
            number(row.get(field), field, allow_zero=True)
    return summary, timing, stages


def read_metrics(model: Path, filename: str):
    data = json.loads((model / filename).read_text())
    # Accept both the direct metrics.py format and the historical model wrapper.
    if isinstance(data, dict):
        data = data.get(str(model), data.get(str(model.resolve()), data))
    for step in EVAL_STEPS:
        if not isinstance(data, dict) or not isinstance(data.get(f"ours_{step}"), dict):
            raise ValueError(f"Missing checkpoint ours_{step} in {model / filename}")
    return data


def validate_quality(model, metrics, per_view, expected_names):
    for step in EVAL_STEPS:
        key = f"ours_{step}"
        folder = model / "test" / key
        names = set()
        for image in (folder / "renders").iterdir():
            require_file(image)
            names.add(image.name)
        if not names or (expected_names is not None and names != expected_names):
            raise ValueError(f"Empty or inconsistent render set: {folder}")
        expected_names = names
        for metric in METRICS:
            values = per_view[key].get(metric)
            if not isinstance(values, dict) or values.keys() != names:
                raise ValueError(f"Incomplete per-view {metric} in {folder}")
            average = metrics[key].get(metric)
            for value in [average, *values.values()]:
                if type(value) not in (float, int) or not (
                    math.isfinite(value) or (metric == "PSNR" and value == math.inf)
                ):
                    raise ValueError(f"Invalid {metric} in {folder}: {value!r}")
            # metrics.py reduces FP32 values, so allow roundoff against Python's mean.
            if not math.isclose(average, statistics.mean(values.values()), rel_tol=1e-5, abs_tol=1e-6):
                raise ValueError(f"Inconsistent {metric} mean in {folder}")
    return expected_names


def progress_times(log_path: Path) -> dict[int, float]:
    """Read tqdm elapsed clocks at exact displayed evaluation iterations."""
    require_file(log_path)
    text = log_path.read_bytes().decode("utf-8", "replace").replace("\r", "\n")
    out = {}
    pat = re.compile(r"Training progress:.*?\|\s*(\d+)/30000\s+\[([^\]]+)")
    for m in pat.finditer(text):
        step = int(m.group(1))
        if step not in EVAL_STEPS:
            continue
        clock = m.group(2).split("<", 1)[0].strip()
        parts = clock.split(":")
        try:
            sec = sum(float(v) * (60 ** i) for i, v in enumerate(reversed(parts)))
        except ValueError:
            continue
        if math.isfinite(sec) and sec > 0:
            out[step] = sec
    return out


def gpu_stats(path: Path) -> dict:
    mem, util, temp = [], [], []
    # This runner requests CSV with no header and no units in this exact order:
    # timestamp,temp,power,graphics_clock,memory_clock,memory_used,total,utilization.
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) != 8:
                raise ValueError(f"Malformed GPU sample: {path}")
            temp.append(number(r[1], f"{path} temperature"))
            mem.append(number(r[5], f"{path} memory", allow_zero=True))
            util.append(number(r[7], f"{path} utilization", allow_zero=True))
    if not mem or max(mem) == 0 or max(util) > 100:
        raise ValueError(f"Invalid GPU samples: {path}")
    return {
        "peak_sampled_vram_mib": max(mem),
        "mean_gpu_utilization_pct": statistics.mean(util),
        "peak_gpu_temperature_c": max(temp),
    }


def read_tensorboard_scalars(model: Path, method: str) -> tuple[list[dict], dict]:
    records, latest = [], {}
    ea = EventAccumulator(str(model), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    wanted = TRAIN_TAGS + TEST_TAGS
    missing = set(wanted).difference(tags)
    if missing:
        raise ValueError(f"Missing TensorBoard tags {sorted(missing)}: {model}")
    for tag in tags:
        if tag not in wanted:
            continue
        values = ea.Scalars(tag)
        expected = STEPS if tag in TRAIN_TAGS else EVAL_STEPS
        if [e.step for e in values] != list(expected):
            raise ValueError(f"Incomplete TensorBoard steps for {tag}: {model}")
        for e in values:
            valid = math.isfinite(e.value) or (tag == "test/loss_viewpoint - psnr" and e.value == math.inf)
            if not valid or not math.isfinite(e.wall_time) or (tag in ("total_points", "iter_time") and e.value <= 0):
                raise ValueError(f"Invalid TensorBoard {tag} at {e.step}: {model}")
            records.append({"method": method, "tag": tag, "iteration": e.step,
                            "wall_time_epoch_s": e.wall_time, "value": e.value})
        latest[tag] = values[-1]
    return records, latest


def main():
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, default=here.parents[1] / "output/final_extension/playroom_30k")
    ap.add_argument("--log-root", type=Path, default=here.parents[1] / "output/final_extension/logs")
    ap.add_argument("--out", type=Path, default=here / "results")
    ap.add_argument("--overwrite", action="store_true", help="replace only derived CSVs in --out")
    args = ap.parse_args()
    targets = [args.out / n for n in ("long_training_runs.csv", "long_training_intervals.csv",
                                      "long_training_quality.csv", "training_scalars.csv",
                                      "long_training_summary.csv", "time_to_quality.csv",
                                      "long_training_per_view_quality.csv",
                                      "long_training_iteration_timing.csv")]
    targets.extend(args.out / "configs" / f"{m}_cfg_args.txt" for m in METHODS)
    existing = [p for p in targets if p.exists()]
    if existing and not args.overwrite:
        ap.error("derived result files already exist; pass --overwrite to regenerate them: " +
                 ", ".join(str(p) for p in existing))

    runs, intervals, quality, per_view_quality, scalar_records, iteration_timing = [], [], [], [], [], []
    # Read all three runs before creating or replacing any derived files.
    camera_names = None
    for method in METHODS:
        model = args.run_root / method
        require_file(model / "cfg_args")
        e2e, exit_code = read_wall(args.log_root / f"playroom_30k_{method}_wall.txt")
        times = progress_times(args.log_root / f"playroom_30k_{method}.log")
        gpu = gpu_stats(args.log_root / f"playroom_30k_{method}_gpu.csv")
        counts = {step: ply_vertices(model / f"point_cloud/iteration_{step}/point_cloud.ply")
                  for step in EVAL_STEPS}
        summary, timing, stages = read_timing(model)
        model_metrics = read_metrics(model, "results.json")
        per_view_data = read_metrics(model, "per_view.json")
        camera_names = validate_quality(model, model_metrics, per_view_data, camera_names)
        tb_rows, tb_latest = read_tensorboard_scalars(model, method)
        scalar_records.extend(tb_rows)
        row = {
            "scene": "Playroom", "run_id": f"{method}_seed0_30k", "method": method,
            "arc_backend": {"baseline": "AtomicAdd", "arc": "SW-B", "combined": "SW-B"}[method],
            "ssim_backend": "fused" if method == "combined" else "torch",
            "seed": 0, "iterations": 30000, "threshold": 8, "resolution": "1264x832",
            "run_count": 1, "run_to_run_sd": "NA (one run)",
            "e2e_training_time_s": e2e,
            "training_loop_time_s": summary["training_loop_wall_s"],
            "cuda_event_iteration_mean_ms": summary["mean_cuda_event_iteration_ms"],
            "training_iteration_rows": len(timing),
            **gpu,
            "final_gaussian_count": counts[30000],
            "final_training_loss": tb_latest["train_loss_patches/total_loss"].value,
            "final_l1_loss": tb_latest["train_loss_patches/l1_loss"].value,
            "final_training_loss_ema": stages[-1]["training_loss_ema"],
            "training_loss_kind": "TensorBoard final step scalar; training_loss_ema is separately recorded at the last 5k boundary",
            "exit_code": exit_code,
            "final_psnr": model_metrics["ours_30000"]["PSNR"],
            "final_ssim": model_metrics["ours_30000"]["SSIM"],
            "final_lpips": model_metrics["ours_30000"]["LPIPS"],
            "quality_test_views": len(camera_names),
        }
        runs.append(row)
        iteration_timing.extend({"scene": "Playroom", "method": method,
                                 "iteration": t["iteration"],
                                 "cuda_event_render_loss_backward_ms": t["cuda_event_render_loss_backward_ms"]}
                                for t in timing)
        for step in EVAL_STEPS:
            key = f"ours_{step}"
            vals = model_metrics[key]
            quality.append({"scene": "Playroom", "method": method, "iteration": step,
                            "cumulative_training_loop_time_s_tqdm": times.get(step),
                            "psnr": vals["PSNR"], "ssim": vals["SSIM"], "lpips": vals["LPIPS"],
                            "quality_source": "results.json written by official metrics.py",
                            "time_source": "tqdm displayed elapsed at exact evaluation iteration; approximate to display resolution"})
            values = per_view_data[key]
            for name in sorted(camera_names):
                per_view_quality.append({"scene": "Playroom", "method": method, "iteration": step,
                                         "camera_id": name, "psnr": values["PSNR"][name],
                                         "ssim": values["SSIM"][name], "lpips": values["LPIPS"][name],
                                         "source": "per_view.json written by official metrics.py"})
        for s in stages:
            intervals.append({"scene": "Playroom", "method": method, **s})

    write_rows(args.out / "long_training_runs.csv", runs)
    write_rows(args.out / "long_training_intervals.csv", intervals)
    write_rows(args.out / "long_training_quality.csv", quality)
    write_rows(args.out / "long_training_per_view_quality.csv", per_view_quality)
    write_rows(args.out / "training_scalars.csv", scalar_records)
    write_rows(args.out / "long_training_iteration_timing.csv", iteration_timing)
    config_dir = args.out / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        src, dst = args.run_root / method / "cfg_args", config_dir / f"{method}_cfg_args.txt"
        shutil.copyfile(src, dst)
    times = {r["method"]: r["e2e_training_time_s"] for r in runs}
    for row in runs:
        duration = row["e2e_training_time_s"]
        row["speedup_vs_baseline"] = times["baseline"] / duration
        row["incremental_speedup_vs_arc"] = times["arc"] / duration if row["method"] == "combined" else None
        row["e2e_training_time_sample_sd_s"] = "NA (one run)"
    write_rows(args.out / "long_training_summary.csv", runs)
    write_rows(args.out / "time_to_quality.csv", [
        {"scene": q["scene"], "method": q["method"], "iteration": q["iteration"],
         "cumulative_training_loop_time_s_tqdm": q["cumulative_training_loop_time_s_tqdm"],
         "psnr": q["psnr"], "ssim": q["ssim"], "lpips": q["lpips"],
         "interpretation": "Observed quality/time point only; no interpolation"} for q in quality])

    print(f"Aggregated {len(runs)} run rows and {len(intervals)} interval rows into {args.out}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as exc:
        raise SystemExit(f"Cannot aggregate training runs: {exc}") from exc
