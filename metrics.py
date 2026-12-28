#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import json
import math
import sys
from argparse import ArgumentParser
from pathlib import Path

import torch
import torchvision.transforms.functional as tf
from PIL import Image
from tqdm import tqdm

from lpipsPyTorch import lpips
from utils.image_utils import psnr
from utils.loss_utils import ssim


def read_rgb(path):
    if not path.is_file():
        raise ValueError(f"Expected an image file: {path}")
    with Image.open(path) as image:
        if image.mode not in ("RGB", "RGBA"):
            raise ValueError(f"Expected RGB or RGBA at {path}, got {image.mode}")
        return tf.to_tensor(image)[:3].unsqueeze(0)


def read_pairs(method):
    renders, gt = method / "renders", method / "gt"
    names = {p.name for p in renders.iterdir()}
    targets = {p.name for p in gt.iterdir()}
    if names != targets:
        raise ValueError(f"Unpaired images in {method}: {sorted(names ^ targets)}")
    if not names:
        raise ValueError(f"No paired images in {method}")
    pairs = {}
    for name in sorted(names):
        image, target = read_rgb(renders / name), read_rgb(gt / name)
        if image.shape != target.shape:
            raise ValueError(f"Shape mismatch in {method}/{name}: {image.shape} vs {target.shape}")
        pairs[name] = image, target
    return pairs


@torch.no_grad()
def score_method(method, device):
    pairs = read_pairs(method)
    scores = {"SSIM": {}, "PSNR": {}, "LPIPS": {}}
    for name, (image, target) in tqdm(pairs.items(), desc="Metric evaluation progress"):
        image, target = image.to(device), target.to(device)
        values = {
            "SSIM": ssim(image, target).item(),
            "PSNR": psnr(image, target).item(),
            "LPIPS": lpips(image, target, net_type="vgg").item(),
        }
        for metric, value in values.items():
            # Zero MSE has positive infinite PSNR. Keep the existing numeric
            # Infinity representation used by Python's JSON reader and writer.
            if not math.isfinite(value) and not (
                metric == "PSNR" and value == math.inf and torch.equal(image, target)
            ):
                raise ValueError(f"Invalid {metric}={value} for {method}/{name}")
            scores[metric][name] = value

    means = {}
    for metric, views in scores.items():
        mean = torch.tensor(list(views.values())).mean().item()
        if not math.isfinite(mean) and not (metric == "PSNR" and math.inf in views.values()):
            raise ValueError(f"Invalid {metric} mean in {method}: {mean}")
        means[metric] = mean
        print(f"  {metric:<5}: {mean:12.7f}")
    return means, scores


def evaluate(model_paths, device="cuda:0"):
    failed = False
    for model in map(Path, model_paths):
        print("Scene:", model)
        try:
            test_dir = model / "test"
            methods = sorted(path for path in test_dir.iterdir() if path.is_dir())
            if not methods:
                raise ValueError(f"No checkpoints in {test_dir}")

            summary, per_view = {}, {}
            for method in methods:
                print("Method:", method.name)
                summary[method.name], per_view[method.name] = score_method(method, device)

            # Validate all checkpoints before touching either previous result.
            (model / "results.json").write_text(json.dumps(summary, indent=True))
            (model / "per_view.json").write_text(json.dumps(per_view, indent=True))
        except Exception as error:
            print(f"Unable to compute metrics for {model}: {type(error).__name__}: {error}",
                  file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate rendered test views on CUDA")
    parser.add_argument("--model_paths", "-m", required=True, nargs="+")
    args = parser.parse_args()
    sys.exit(evaluate(args.model_paths))
