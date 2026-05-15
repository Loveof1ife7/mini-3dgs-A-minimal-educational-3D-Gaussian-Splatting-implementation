from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import gsplat

from config.config import TrainingConfig
from main import build_demo_camera, build_demo_gaussians
from src.core.renderer import GaussianRenderer, RenderSettings
from src.utils.io_utils import IOUtils


def _camera_intrinsics(camera) -> torch.Tensor:
    fx = 0.5 * camera._width / math.tan(camera._FoVx * 0.5)
    fy = 0.5 * camera._height / math.tan(camera._FoVy * 0.5)
    return torch.tensor(
        [[fx, 0.0, camera._width * 0.5], [0.0, fy, camera._height * 0.5], [0.0, 0.0, 1.0]],
        device=camera.image.device if camera.image is not None else torch.device("cuda"),
        dtype=torch.float32,
    )


def _run_ours(renderer: GaussianRenderer, camera, model, bg: torch.Tensor, image_size: int) -> torch.Tensor:
    settings = RenderSettings(
        image_height=image_size,
        image_width=image_size,
        bg_color=bg,
        raster_backend="triton",
    )
    return renderer.render(camera, model, settings)["image"].permute(1, 2, 0).unsqueeze(0)


def _run_gsplat(camera, model, bg: torch.Tensor, image_size: int) -> torch.Tensor:
    means = model.get_xyz.float()
    quats = model.get_rotation.float()
    scales = model.get_scaling.float()
    opacities = model.get_opacity.squeeze(-1).float()
    colors = torch.sigmoid(model.get_features[:, 0, :]).float()
    viewmats = camera.world_view_transform().to(device=means.device, dtype=torch.float32).unsqueeze(0)
    Ks = _camera_intrinsics(camera).unsqueeze(0)

    render, _, _ = gsplat.rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=image_size,
        height=image_size,
        backgrounds=bg.float(),
        packed=True,
        tile_size=16,
        render_mode="RGB",
    )
    return render


def _benchmark(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / iters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare mini-3dgs Triton renderer with gsplat.")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output-dir", type=str, default="results/compare_gsplat")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this comparison.")

    device = torch.device("cuda")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainingConfig(image_height=args.image_size, image_width=args.image_size, device="cuda")
    camera = build_demo_camera(args.image_size, device)
    model = build_demo_gaussians(cfg, args.num_points, device)
    bg = torch.tensor([0.99, 0.985, 0.97], device=device)
    renderer = GaussianRenderer(tile_size=16, raster_backend="triton")

    ours = _run_ours(renderer, camera, model, bg, args.image_size)
    theirs = _run_gsplat(camera, model, bg, args.image_size)

    IOUtils.save_image(ours[0].permute(2, 0, 1), str(output_dir / "render_triton_ours.png"))
    IOUtils.save_image(theirs[0].permute(2, 0, 1), str(output_dir / "render_gsplat.png"))

    ours_ms = _benchmark(lambda: _run_ours(renderer, camera, model, bg, args.image_size), args.warmup, args.iters)
    gsplat_ms = _benchmark(lambda: _run_gsplat(camera, model, bg, args.image_size), args.warmup, args.iters)

    mad = float((ours - theirs).abs().mean().detach().cpu())
    max_abs = float((ours - theirs).abs().max().detach().cpu())
    speed_ratio = ours_ms / max(gsplat_ms, 1e-6)

    metrics = {
        "image_size": args.image_size,
        "num_points": args.num_points,
        "warmup": args.warmup,
        "iters": args.iters,
        "ours_triton_ms": ours_ms,
        "gsplat_ms": gsplat_ms,
        "ours_over_gsplat": speed_ratio,
        "mean_abs_diff": mad,
        "max_abs_diff": max_abs,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(
        "\n".join(
            [
                "# Triton vs gsplat",
                "",
                f"- image size: `{args.image_size}x{args.image_size}`",
                f"- gaussians: `{args.num_points}`",
                f"- ours (triton): `{ours_ms:.3f} ms`",
                f"- gsplat: `{gsplat_ms:.3f} ms`",
                f"- ours / gsplat: `{speed_ratio:.2f}x`",
                f"- mean absolute image diff: `{mad:.6f}`",
                f"- max absolute image diff: `{max_abs:.6f}`",
            ]
        ),
        encoding="utf-8",
    )

    print(f"ours (triton): {ours_ms:.3f} ms")
    print(f"gsplat:        {gsplat_ms:.3f} ms")
    print(f"ours/gsplat:   {speed_ratio:.2f}x")
    print(f"mean abs diff: {mad:.6f}")
    print(f"max abs diff:  {max_abs:.6f}")
    print(f"artifacts: {output_dir}")


if __name__ == "__main__":
    main()
