#!/usr/bin/env python3
"""Aggregate completed Playroom 30k runs with CPU-only CSV/JSON/TensorBoard parsing."""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import statistics
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


METHODS = ("baseline", "arc", "combined")
EVAL_STEPS = (7000, 15000, 30000)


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


def ply_vertices(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open("rb") as f:
        for line in f:
            s = line.decode("ascii", "ignore").strip()
            if s.startswith("element vertex "):
                return int(s.split()[-1])
            if s == "end_header":
                break
    return None


def wall_seconds(text: str) -> float | None:
    p = re.search(r"e2e_training_wall_s=([0-9.]+)", text)
    return float(p.group(1)) if p else None


def progress_times(log_path: Path) -> dict[int, float]:
    """Read tqdm elapsed clocks at exact displayed evaluation iterations."""
    if not log_path.exists():
        return {}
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
        out[step] = sec
    return out


def gpu_stats(path: Path) -> dict:
    if not path.exists():
        return {"peak_sampled_vram_mib": None, "mean_gpu_utilization_pct": None,
                "peak_gpu_temperature_c": None}
    def number(s):
        s = s.strip().split()[0] if s.strip() else ""
        try:
            return float(s)
        except (TypeError, ValueError):
            return None
    mem, util, temp = [], [], []
    # This runner requests CSV with no header and no units in this exact order:
    # timestamp,temp,power,graphics_clock,memory_clock,memory_used,total,utilization.
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) < 8:
                continue
            for value, dest in ((r[1], temp), (r[5], mem), (r[7], util)):
                x = number(value)
                if x is not None:
                    dest.append(x)
    return {
        "peak_sampled_vram_mib": max(mem) if mem else None,
        "mean_gpu_utilization_pct": statistics.mean(util) if util else None,
        "peak_gpu_temperature_c": max(temp) if temp else None,
    }


def read_tensorboard_scalars(model: Path, method: str) -> tuple[list[dict], dict]:
    records, latest = [], {}
    if not model.exists():
        return records, latest
    try:
        ea = EventAccumulator(str(model), size_guidance={"scalars": 0})
        ea.Reload()
    except Exception:
        return records, latest
    wanted = {
        "train_loss_patches/total_loss", "train_loss_patches/l1_loss", "iter_time",
        "total_points", "test/loss_viewpoint - psnr", "test/loss_viewpoint - l1_loss",
    }
    for tag in ea.Tags().get("scalars", []):
        if tag not in wanted:
            continue
        values = ea.Scalars(tag)
        for e in values:
            records.append({"method": method, "tag": tag, "iteration": e.step,
                            "wall_time_epoch_s": e.wall_time, "value": e.value})
        if values:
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
    for method in METHODS:
        model = args.run_root / method
        sidecar = args.log_root / f"playroom_30k_{method}_wall.txt"
        e2e = wall_seconds(sidecar.read_text(errors="replace")) if sidecar.exists() else None
        summary_path = model / "training_loop_summary.csv"
        stage_path = model / "training_stage_timing.csv"
        timing_path = model / "training_timing.csv"
        summary = read_rows(summary_path)[0] if summary_path.exists() else {}
        stages = read_rows(stage_path) if stage_path.exists() else []
        tb_rows, tb_latest = read_tensorboard_scalars(model, method)
        scalar_records.extend(tb_rows)
        gpu = gpu_stats(args.log_root / f"playroom_30k_{method}_gpu.csv")
        final_ema = stages[-1].get("training_loss_ema") if stages else None
        row = {
            "scene": "Playroom", "run_id": f"{method}_seed0_30k", "method": method,
            "arc_backend": {"baseline": "AtomicAdd", "arc": "SW-B", "combined": "SW-B"}[method],
            "ssim_backend": "fused" if method == "combined" else "torch",
            "seed": 0, "iterations": 30000, "threshold": 8, "resolution": "1264x832",
            "run_count": 1, "run_to_run_sd": "NA (one run)",
            "e2e_training_time_s": e2e,
            "training_loop_time_s": summary.get("training_loop_wall_s"),
            "cuda_event_iteration_mean_ms": summary.get("mean_cuda_event_iteration_ms"),
            "training_iteration_rows": sum(1 for _ in read_rows(timing_path)) if timing_path.exists() else 0,
            **gpu,
            "final_gaussian_count": ply_vertices(model / "point_cloud/iteration_30000/point_cloud.ply"),
            "final_training_loss": (tb_latest.get("train_loss_patches/total_loss").value
                                    if tb_latest.get("train_loss_patches/total_loss") is not None else None),
            "final_l1_loss": (tb_latest.get("train_loss_patches/l1_loss").value
                              if tb_latest.get("train_loss_patches/l1_loss") is not None else None),
            "final_training_loss_ema": final_ema,
            "training_loss_kind": "TensorBoard final step scalar; training_loss_ema is separately recorded at the last 5k boundary",
            "exit_code": (sidecar.read_text(errors="replace").split("train_exit_code=")[-1].strip().splitlines()[0]
                          if sidecar.exists() and "train_exit_code=" in sidecar.read_text(errors="replace") else None),
        }
        runs.append(row)
        if timing_path.exists():
            iteration_timing.extend({"scene": "Playroom", "method": method,
                                     "iteration": t["iteration"],
                                     "cuda_event_render_loss_backward_ms": t["cuda_event_render_loss_backward_ms"]}
                                    for t in read_rows(timing_path))
        times = progress_times(args.log_root / f"playroom_30k_{method}.log")
        result_path = model / "results.json"
        metrics = json.loads(result_path.read_text()) if result_path.exists() else {}
        if "ours_30000" in metrics:
            model_metrics = metrics
        else:
            model_metrics = metrics.get(str(model), metrics.get(str(model.resolve()), {}))
        final_quality = model_metrics.get("ours_30000", {}) if isinstance(model_metrics, dict) else {}
        row.update({"final_psnr": final_quality.get("PSNR"),
                    "final_ssim": final_quality.get("SSIM"),
                    "final_lpips": final_quality.get("LPIPS"),
                    "quality_test_views": sum(1 for _ in (model / "test/ours_30000/renders").glob("*"))})
        for step in EVAL_STEPS:
            key = f"ours_{step}"
            vals = model_metrics.get(key, {}) if isinstance(model_metrics, dict) else {}
            quality.append({"scene": "Playroom", "method": method, "iteration": step,
                            "cumulative_training_loop_time_s_tqdm": times.get(step),
                            "psnr": vals.get("PSNR"), "ssim": vals.get("SSIM"), "lpips": vals.get("LPIPS"),
                            "quality_source": "results.json written by official metrics.py" if result_path.exists() else "NA",
                            "time_source": "tqdm displayed elapsed at exact evaluation iteration; approximate to display resolution"})
        per_view_path = model / "per_view.json"
        if per_view_path.exists():
            per_view_data = json.loads(per_view_path.read_text())
            if "ours_30000" not in per_view_data:
                per_view_data = per_view_data.get(str(model), per_view_data.get(str(model.resolve()), {}))
            for step in EVAL_STEPS:
                values = per_view_data.get(f"ours_{step}", {})
                camera_names = set(values.get("PSNR", {})) & set(values.get("SSIM", {})) & set(values.get("LPIPS", {}))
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
        if src.exists():
            shutil.copyfile(src, dst)
    successful = [r for r in runs if r.get("exit_code") == "0" and r.get("e2e_training_time_s") is not None]
    if successful:
        baseline = next((float(r["e2e_training_time_s"]) for r in successful if r["method"] == "baseline"), None)
        for r in successful:
            e2e = float(r["e2e_training_time_s"])
            r["speedup_vs_baseline"] = baseline / e2e if baseline else None
            r["incremental_speedup_vs_arc"] = None
            r["e2e_training_time_sample_sd_s"] = "NA (one run)"
        arc = next((float(r["e2e_training_time_s"]) for r in successful if r["method"] == "arc"), None)
        for r in successful:
            if arc and r["method"] == "combined":
                r["incremental_speedup_vs_arc"] = arc / float(r["e2e_training_time_s"])
        write_rows(args.out / "long_training_summary.csv", successful)
        write_rows(args.out / "time_to_quality.csv", [
            {"scene": q["scene"], "method": q["method"], "iteration": q["iteration"],
             "cumulative_training_loop_time_s_tqdm": q["cumulative_training_loop_time_s_tqdm"],
             "psnr": q["psnr"], "ssim": q["ssim"], "lpips": q["lpips"],
             "interpretation": "Observed quality/time point only; no interpolation"} for q in quality])

    print(f"Aggregated {len(runs)} run rows and {len(intervals)} interval rows into {args.out}")


if __name__ == "__main__":
    main()
