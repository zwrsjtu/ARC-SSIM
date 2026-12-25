#!/usr/bin/env python3
"""Copy unchanged common 30k renders at low/median/high Baseline-PSNR views."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image


METHODS = ("baseline", "arc", "combined")


def nested_for_model(data: dict, model: Path) -> dict:
    # The official metrics.py currently writes each requested model's object
    # directly to results.json/per_view.json when called with one -m path.
    if "ours_30000" in data:
        return data
    for key in (str(model), str(model.resolve())):
        if key in data:
            return data[key]
    if len(data) == 1:
        return next(iter(data.values()))
    raise KeyError(f"Cannot identify model entry in metrics: {model}")


def load_per_view(path: Path, model: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return nested_for_model(data, model)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    here = Path(__file__).resolve().parents[1]
    root = here.parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, default=root / "output/final_extension/playroom_30k")
    ap.add_argument("--out", type=Path, default=here / "images/playroom_30k")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing image selection: {args.out}")

    model_paths = {m: args.run_root / m for m in METHODS}
    per_view = {m: load_per_view(model_paths[m] / "per_view.json", model_paths[m]) for m in METHODS}
    metric_keys = ("PSNR", "SSIM", "LPIPS")
    name_sets = [set(per_view[m][f"ours_30000"]["PSNR"]) for m in METHODS]
    common = set.intersection(*name_sets)
    for m in METHODS:
        common &= {p.name for p in (model_paths[m] / "test/ours_30000/renders").glob("*") if p.is_file()}
    if not common:
        raise RuntimeError("No common camera render files found at iteration 30000")
    ranked = sorted(common, key=lambda n: (float(per_view["baseline"]["ours_30000"]["PSNR"][n]), n))
    positions = (0, (len(ranked) - 1) // 2, len(ranked) - 1)
    chosen = [ranked[i] for i in positions]

    rows = []
    for idx, name in enumerate(chosen, start=1):
        folder = args.out / f"view_{idx:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        gt_sources = [model_paths[m] / "test/ours_30000/gt" / name for m in METHODS]
        gt_hashes = {sha256(p) for p in gt_sources}
        if len(gt_hashes) != 1:
            raise RuntimeError(f"Ground truth differs across method outputs for {name}")
        gt_dst = folder / f"ground_truth{name[name.rfind('.'):]}"
        shutil.copyfile(gt_sources[0], gt_dst)
        with Image.open(gt_dst) as im:
            width, height = im.size
        rows.append({"scene": "Playroom", "camera_id": name, "method": "Ground Truth",
                     "run_id": "shared_test_camera", "iteration": 30000,
                     "resolution": f"{width}x{height}", "original_file": str(gt_sources[0]),
                     "package_file": gt_dst.relative_to(here).as_posix(), "sha256": sha256(gt_dst),
                     "psnr": "NA", "ssim": "NA", "lpips": "NA",
                     "selection_rule": "View chosen from low/median/high Baseline PSNR ranks at 30k"})
        for method in METHODS:
            src = model_paths[method] / "test/ours_30000/renders" / name
            label = {"baseline": "Baseline", "arc": "ARC-SW-B", "combined": "ARC-SW-B+FusedSSIM"}[method]
            dst = folder / f"{method}{name[name.rfind('.'):]}"
            shutil.copyfile(src, dst)
            vals = {metric: per_view[method]["ours_30000"][metric][name] for metric in metric_keys}
            rows.append({"scene": "Playroom", "camera_id": name, "method": label,
                         "run_id": method + "_seed0_30k", "iteration": 30000,
                         "resolution": f"{width}x{height}", "original_file": str(src),
                         "package_file": dst.relative_to(here).as_posix(), "sha256": sha256(dst),
                         "psnr": vals["PSNR"], "ssim": vals["SSIM"], "lpips": vals["LPIPS"],
                         "selection_rule": "View chosen from low/median/high Baseline PSNR ranks at 30k"})
    manifest = args.out / "image_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"selected {chosen}; copied {len(chosen) * 4} unchanged image files; manifest={manifest}")


if __name__ == "__main__":
    main()
