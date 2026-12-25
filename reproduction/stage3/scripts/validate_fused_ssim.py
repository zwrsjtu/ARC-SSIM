#!/usr/bin/env python3
"""Compare original 3DGS SSIM and pinned Fused SSIM on CUDA."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0, str(ROOT))
from utils.loss_utils import l1_loss, ssim as torch_ssim
from fused_ssim import fused_ssim


def score(x, y, backend):
    if backend == "torch":
        return torch_ssim(x, y)
    return fused_ssim(x.unsqueeze(0), y.unsqueeze(0), padding="same")


def error_metrics(actual, reference):
    diff = actual - reference
    a = torch.linalg.vector_norm(actual).item()
    r = torch.linalg.vector_norm(reference).item()
    return {
        "max_abs": float(diff.abs().max().item()),
        "mean_abs": float(diff.abs().mean().item()),
        "relative_l2": float(torch.linalg.vector_norm(diff).item() / max(r, 1e-30)),
        "cosine_similarity": float(torch.nn.functional.cosine_similarity(
            actual.reshape(1, -1), reference.reshape(1, -1), dim=1, eps=1e-30).item()),
        "finite": bool(torch.isfinite(actual).all().item() and torch.isfinite(reference).all().item()),
    }


def load_rgb(path, device):
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).to(device).contiguous()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-pair", action="append", nargs=3, metavar=("NAME", "RENDER", "GROUND_TRUTH"), default=[])
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this operator validation")
    if args.output_dir.exists():
        raise SystemExit(f"Refusing to overwrite output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    cases = []

    x = torch.rand((3, 63, 71), device=device)
    y = torch.rand_like(x)
    cases.append(("random_non_aligned", x, y))
    cases.append(("identical_random", x, x.clone()))
    cases.append(("all_zero", torch.zeros((3, 47, 59), device=device), torch.zeros((3, 47, 59), device=device)))
    cases.append(("constant", torch.full((3, 48, 61), .37, device=device), torch.full((3, 48, 61), .62, device=device)))
    yy, xx = torch.meshgrid(torch.arange(65, device=device), torch.arange(67, device=device), indexing="ij")
    checker = ((xx + yy) % 2).float().unsqueeze(0).expand(3, -1, -1).contiguous()
    cases.append(("high_contrast_checkerboard", checker, 1.0 - checker))
    edge_x = torch.zeros((3, 31, 37), device=device)
    edge_y = torch.zeros_like(edge_x)
    edge_x[:, 0, :] = torch.linspace(0, 1, 37, device=device)
    edge_y[:, -1, :] = torch.linspace(1, 0, 37, device=device)
    edge_x[:, :, -1] = .75
    edge_y[:, :, 0] = .25
    cases.append(("boundary_values", edge_x.contiguous(), edge_y.contiguous()))
    for name, render_path, gt_path in args.image_pair:
        a, b = load_rgb(render_path, device), load_rgb(gt_path, device)
        if a.shape != b.shape:
            raise SystemExit(f"Shape mismatch for {name}: {tuple(a.shape)} != {tuple(b.shape)}")
        cases.append((name, a, b))

    fwd_rows, grad_rows = [], []
    lam = .2
    for name, image, target in cases:
        x0 = image.detach().float().contiguous().requires_grad_(True)
        x1 = image.detach().float().contiguous().requires_grad_(True)
        y = target.detach().float().contiguous()
        s0, s1 = score(x0, y, "torch"), score(x1, y, "fused")
        (s0 * 1.0).backward()
        (s1 * 1.0).backward()
        sm = error_metrics(x1.grad, x0.grad)

        l0x = image.detach().float().contiguous().requires_grad_(True)
        l1x = image.detach().float().contiguous().requires_grad_(True)
        loss0 = (1 - lam) * l1_loss(l0x, y) + lam * (1 - score(l0x, y, "torch"))
        loss1 = (1 - lam) * l1_loss(l1x, y) + lam * (1 - score(l1x, y, "fused"))
        loss0.backward()
        loss1.backward()
        lm = error_metrics(l1x.grad, l0x.grad)
        fwd_rows.append({
            "case": name, "height": image.shape[-2], "width": image.shape[-1],
            "torch_ssim": float(s0.item()), "fused_ssim": float(s1.item()),
            "absolute_error": float((s0 - s1).abs().item()),
            "relative_error": float((s0 - s1).abs().item() / max(abs(float(s0.item())), 1e-30)),
            "all_finite": bool(torch.isfinite(s0).all().item() and torch.isfinite(s1).all().item()),
        })
        grad_rows.append({
            "case": name, "ssim_gradient_max_abs_error": sm["max_abs"],
            "ssim_gradient_mean_abs_error": sm["mean_abs"],
            "ssim_gradient_relative_l2_error": sm["relative_l2"],
            "ssim_gradient_cosine_similarity": sm["cosine_similarity"],
            "loss_gradient_max_abs_error": lm["max_abs"],
            "loss_gradient_mean_abs_error": lm["mean_abs"],
            "loss_gradient_relative_l2_error": lm["relative_l2"],
            "loss_gradient_cosine_similarity": lm["cosine_similarity"],
            "all_gradients_finite": sm["finite"] and lm["finite"],
        })
        print(f"{name}: forward_abs={fwd_rows[-1]['absolute_error']:.3e}; "
              f"SSIM_grad_relL2={sm['relative_l2']:.3e}; loss_grad_relL2={lm['relative_l2']:.3e}; "
              f"finite={grad_rows[-1]['all_gradients_finite']}", flush=True)

    # Central finite differences on one interior pixel and one border pixel.
    fd_rows = []
    image, target = cases[0][1], cases[0][2]
    eps = 1e-3
    for channel, row, col, location in [(1, 31, 35, "interior"), (0, 0, 0, "boundary")]:
        out = {"pixel_channel": channel, "pixel_y": row, "pixel_x": col, "location": location, "epsilon": eps}
        for backend in ("torch", "fused"):
            x = image.detach().clone().requires_grad_(True)
            loss = (1 - lam) * l1_loss(x, target) + lam * (1 - score(x, target, backend))
            loss.backward()
            analytic = float(x.grad[channel, row, col].item())
            plus, minus = image.detach().clone(), image.detach().clone()
            plus[channel, row, col] += eps
            minus[channel, row, col] -= eps
            with torch.no_grad():
                f_plus = float(((1-lam) * l1_loss(plus, target) + lam * (1-score(plus, target, backend))).item())
                f_minus = float(((1-lam) * l1_loss(minus, target) + lam * (1-score(minus, target, backend))).item())
            finite_difference = (f_plus - f_minus) / (2 * eps)
            out[f"{backend}_analytic"] = analytic
            out[f"{backend}_finite_difference"] = finite_difference
            out[f"{backend}_abs_error"] = abs(analytic - finite_difference)
        fd_rows.append(out)

    for filename, rows in [("ssim_forward_correctness.csv", fwd_rows),
                           ("ssim_gradient_correctness.csv", grad_rows),
                           ("ssim_finite_difference.csv", fd_rows)]:
        with (args.output_dir / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"GPU={torch.cuda.get_device_name(0)}; torch={torch.__version__}; CUDA={torch.version.cuda}")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
