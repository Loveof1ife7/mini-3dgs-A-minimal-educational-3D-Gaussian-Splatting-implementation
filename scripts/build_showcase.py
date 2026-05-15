from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.config import TrainingConfig
from main import benchmark_renderer, build_demo_camera, build_demo_gaussians, render_demo
from src.core.renderer import GaussianRenderer, RenderSettings
from src.utils.io_utils import IOUtils


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build showcase assets for the mini-3dgs portfolio project.")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--output-dir", type=str, default="results/showcase")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--hero-image-size", type=int, default=1280)
    parser.add_argument("--hero-num-points", type=int, default=3072)
    return parser.parse_args()


def _blur_map(alpha: torch.Tensor, kernel_size: int, passes: int = 1) -> torch.Tensor:
    pad = kernel_size // 2
    out = alpha
    for _ in range(passes):
        out = F.avg_pool2d(out, kernel_size=kernel_size, stride=1, padding=pad)
    return out


def _hero_background(image_size: int, device: torch.device) -> torch.Tensor:
    xs = torch.linspace(-1.0, 1.0, image_size, device=device)
    ys = torch.linspace(-1.0, 1.0, image_size, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    top = torch.tensor([0.995, 0.992, 0.985], device=device).view(3, 1, 1)
    bottom = torch.tensor([0.975, 0.965, 0.950], device=device).view(3, 1, 1)
    mix = ((grid_y + 1.0) * 0.5).clamp(0.0, 1.0)
    gradient = top * (1.0 - mix) + bottom * mix

    glow_a = torch.exp(-((grid_x + 0.18) ** 2 + (grid_y - 0.02) ** 2) / 0.12)
    glow_b = torch.exp(-((grid_x - 0.12) ** 2 + (grid_y + 0.18) ** 2) / 0.28)
    glow = (
        torch.tensor([0.16, 0.11, 0.03], device=device).view(3, 1, 1) * glow_a
        + torch.tensor([0.08, 0.05, 0.02], device=device).view(3, 1, 1) * glow_b
    )

    cloud_a = torch.exp(-((grid_x + 0.42) ** 2 + (grid_y + 0.35) ** 2) / 0.20)
    cloud_b = torch.exp(-((grid_x - 0.48) ** 2 + (grid_y - 0.28) ** 2) / 0.25)
    cloud_c = torch.exp(-((grid_x + 0.05) ** 2 + (grid_y - 0.52) ** 2) / 0.18)
    clouds = 0.045 * cloud_a + 0.030 * cloud_b + 0.025 * cloud_c

    paper = (
        0.006 * torch.sin(26.0 * grid_x + 11.0 * grid_y)
        + 0.005 * torch.sin(17.0 * grid_y - 9.0 * grid_x)
        + 0.004 * torch.sin(41.0 * (grid_x + grid_y))
    )

    bg = gradient + glow + clouds.unsqueeze(0) + paper.unsqueeze(0)
    return bg.clamp(0.0, 1.0)


def _render_hero(config: TrainingConfig, output_path: Path, num_points: int) -> Path:
    device = torch.device("cuda" if config.device == "cuda" and torch.cuda.is_available() else "cpu")
    camera = build_demo_camera(config.image_width, device)
    gaussians = build_demo_gaussians(config, num_points=num_points, device=device)
    renderer = GaussianRenderer(tile_size=config.tile_size, raster_backend="triton")
    black = torch.zeros(3, device=device)
    result = renderer.render(
        camera,
        gaussians,
        RenderSettings(
            image_height=config.image_height,
            image_width=config.image_width,
            bg_color=black,
            raster_backend="triton",
        ),
    )

    bg = _hero_background(config.image_width, device)
    alpha = result["alpha"].unsqueeze(0)
    glow_soft = _blur_map(alpha, kernel_size=61, passes=2)[0]
    glow_mid = _blur_map(alpha, kernel_size=31, passes=2)[0]
    glow_core = _blur_map(alpha, kernel_size=15, passes=1)[0]

    hero = bg.clone()
    hero = hero + torch.tensor([0.26, 0.16, 0.05], device=device).view(3, 1, 1) * glow_soft
    hero = hero + torch.tensor([0.20, 0.10, 0.02], device=device).view(3, 1, 1) * glow_mid
    hero = hero + torch.tensor([0.10, 0.06, 0.02], device=device).view(3, 1, 1) * glow_core
    hero = hero * (1.0 - result["alpha"]) + result["image"]
    hero = hero + torch.tensor([0.04, 0.03, 0.01], device=device).view(3, 1, 1) * glow_core
    IOUtils.save_image(hero.clamp(0.0, 1.0), str(output_path))
    return output_path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = TrainingConfig(
        image_height=args.image_size,
        image_width=args.image_size,
        device=args.device,
    )

    torch_image = render_demo(
        config,
        backend="torch",
        output_path=str(output_dir / "render_torch.png"),
        num_points=args.num_points,
    )
    triton_image = render_demo(
        config,
        backend="triton",
        output_path=str(output_dir / "render_triton.png"),
        num_points=args.num_points,
    )

    hero_config = TrainingConfig(
        image_height=args.hero_image_size,
        image_width=args.hero_image_size,
        device=args.device,
    )
    hero_image = _render_hero(
        hero_config,
        output_path=output_dir / "hero_triton.png",
        num_points=args.hero_num_points,
    )

    torch_ms = benchmark_renderer(config, backend="torch", num_points=args.num_points, iterations=args.iters)
    triton_ms = benchmark_renderer(config, backend="triton", num_points=args.num_points, iterations=args.iters)
    speedup = torch_ms / max(triton_ms, 1e-6)

    payload = {
        "image_size": args.image_size,
        "num_points": args.num_points,
        "iters": args.iters,
        "torch_ms": torch_ms,
        "triton_ms": triton_ms,
        "speedup_vs_torch": speedup,
        "torch_image": str(torch_image),
        "triton_image": str(triton_image),
        "hero_image": str(hero_image),
    }

    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(
        "\n".join(
            [
                "# Showcase Summary",
                "",
                f"- image size: `{args.image_size}x{args.image_size}`",
                f"- gaussians: `{args.num_points}`",
                f"- benchmark iterations: `{args.iters}`",
                f"- torch: `{torch_ms:.3f} ms`",
                f"- triton: `{triton_ms:.3f} ms`",
                f"- speedup: `{speedup:.2f}x`",
                "",
                "## Assets",
                "",
                f"- torch render: `{torch_image}`",
                f"- triton render: `{triton_image}`",
                f"- hero render: `{hero_image}`",
                "",
                "## Narrative",
                "",
                "This project packages a minimal 3D Gaussian Splatting renderer around a Triton port of the",
                "tile-based diff-gaussian-rasterization forward pipeline. The showcase highlights both the",
                "visual output and the renderer speedup over the pure PyTorch baseline.",
            ]
        ),
        encoding="utf-8",
    )

    print(f"showcase assets written to {output_dir}")
    print(f"torch:  {torch_ms:.3f} ms")
    print(f"triton: {triton_ms:.3f} ms")
    print(f"speedup: {speedup:.2f}x")


if __name__ == "__main__":
    main()
