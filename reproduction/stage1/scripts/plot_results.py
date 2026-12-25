#!/usr/bin/env python3
"""Generate publication-style PNG and PDF figures from measured result files."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

METHODS = ["baseline", "sw_b", "sw_s"]
LABELS = {"baseline": "Baseline", "sw_b": "ARC-SW-B", "sw_s": "ARC-SW-S"}
COLORS = {"baseline": "#4C78A8", "sw_b": "#F58518", "sw_s": "#54A24B"}


def rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def number(row, key):
    try:
        value = float(row.get(key, "NA"))
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def save(fig, root, name):
    fig.tight_layout()
    fig.savefig(root / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(root / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def method_map(data):
    return {r.get("method"): r for r in data}


def bar_figure(root, data, field, title, ylabel, name, positive=True):
    lookup = method_map(data)
    keys = [m for m in METHODS if m in lookup and number(lookup[m], field) is not None]
    if not keys:
        return
    vals = [number(lookup[m], field) for m in keys]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    bars = ax.bar([LABELS[m] for m in keys], vals, color=[COLORS[m] for m in keys], width=0.62)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#cccccc", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    if positive:
        ax.set_ylim(bottom=0)
    ax.bar_label(bars, fmt="%.3g", padding=3, fontsize=9)
    save(fig, root, name)


def make_quality(root, data):
    lookup = method_map(data)
    valid_methods = [m for m in METHODS if m in lookup and all(number(lookup[m], k) is not None for k in ("PSNR", "SSIM", "LPIPS"))]
    if not valid_methods:
        return
    fig, axs = plt.subplots(1, 3, figsize=(11.3, 3.8))
    for ax, field, title, ylabel in zip(axs,
            ("PSNR", "SSIM", "LPIPS"),
            ("PSNR", "SSIM", "LPIPS"),
            ("PSNR (dB)", "SSIM", "LPIPS")):
        vals = [number(lookup[m], field) for m in valid_methods]
        bars = ax.bar([LABELS[m] for m in valid_methods], vals, color=[COLORS[m] for m in valid_methods], width=0.62)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#cccccc", linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True)
        ax.bar_label(bars, fmt="%.4g", padding=3, fontsize=8)
        ax.tick_params(axis="x", labelrotation=15)
    save(fig, root, "quality_metrics")


def make_threshold(root, data):
    if not data:
        return
    # Accept either per-mode rows or one row per threshold.
    values = []
    for r in data:
        threshold = number(r, "threshold")
        kernel = number(r, "backward_kernel_time_ms")
        wall = number(r, "training_time_s")
        if threshold is not None and (kernel is not None or wall is not None):
            values.append((threshold, kernel, wall))
    if not values:
        return
    values.sort()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    kernels = [(x, y) for x, y, _ in values if y is not None]
    if kernels:
        ax.plot([x for x, _ in kernels], [y for _, y in kernels], marker="o", label="Backward kernel")
        ax.set_ylabel("Backward kernel time (ms)")
    else:
        ax.set_ylabel("End-to-end training time (s)")
    if not kernels:
        ax.plot([x for x, _, z in values if z is not None], [z for _, _, z in values if z is not None], marker="o")
    ax.set_xlabel("Balance threshold")
    ax.set_title("ARC-SW-B threshold sensitivity")
    ax.grid(True, color="#cccccc", linewidth=0.6, alpha=0.6)
    save(fig, root, "threshold_ablation")


def make_render_comparison(root, repo, iterations):
    paths = {m: repo / "output" / "playroom" / m / "test" / f"ours_{iterations}" for m in METHODS}
    available = {m: p for m, p in paths.items() if (p / "renders").is_dir() and (p / "gt").is_dir()}
    if not available:
        return
    shared = None
    for m, path in available.items():
        names = {p.name for p in (path / "renders").glob("*.png")}
        shared = names if shared is None else shared & names
    if not shared:
        return
    filename = sorted(shared)[0]
    gt = Image.open(next(iter(available.values())) / "gt" / filename).convert("RGB")
    display = [(m, Image.open(p / "renders" / filename).convert("RGB")) for m, p in available.items()]
    fig, axs = plt.subplots(1, len(display) + 1, figsize=(4.1 * (len(display) + 1), 3.4))
    for ax, (method, img) in zip(axs, display):
        ax.imshow(img)
        ax.set_title(LABELS[method])
        ax.axis("off")
    axs[-1].imshow(gt)
    axs[-1].set_title("Ground truth")
    axs[-1].axis("off")
    fig.suptitle(f"Playroom test view {filename}")
    save(fig, root, "render_comparison")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--iterations", type=int, default=7000)
    args = parser.parse_args()
    repo = args.root.resolve()
    fig_root = repo / "reproduction" / "figures"
    fig_root.mkdir(parents=True, exist_ok=True)
    bench = rows(repo / "reproduction" / "results" / "benchmark.csv")
    quality = rows(repo / "reproduction" / "results" / "quality_metrics.csv")
    bar_figure(fig_root, bench, "training_time_s", "End-to-end training time", "Time (s)", "training_time")
    bar_figure(fig_root, bench, "speedup", "End-to-end speedup over baseline", "Speedup (×)", "end_to_end_speedup")
    bar_figure(fig_root, bench, "backward_kernel_time_ms", "Backward rasterization kernel", "Time (ms)", "backward_kernel_time")
    bar_figure(fig_root, bench, "peak_vram_mb", "Peak GPU memory", "Memory (MiB)", "peak_vram")
    make_quality(fig_root, quality)
    make_threshold(fig_root, rows(repo / "reproduction" / "results" / "threshold_ablation.csv"))
    make_render_comparison(fig_root, repo, args.iterations)


if __name__ == "__main__":
    main()
