from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from config.config import ConfigManager, TrainingConfig
from src.core.camera import Camera
from src.core.gaussian_model import GaussianModel
from src.core.renderer import GaussianRenderer, RenderSettings
from src.utils.io_utils import IOUtils


def build_demo_camera(image_size: int, device: torch.device) -> Camera:
    image = torch.zeros((3, image_size, image_size), device=device)
    return Camera(
        uid=0,
        R=np.eye(3, dtype=np.float32),
        T=np.zeros(3, dtype=np.float32),
        FoVx=math.radians(60.0),
        FoVy=math.radians(60.0),
        image=image,
        image_name="demo",
        width=image_size,
        height=image_size,
    )


def build_demo_gaussians(config: TrainingConfig, num_points: int, device: torch.device) -> GaussianModel:
    model = GaussianModel(config).to(device)
    model.create_from_random(num_points, scene_extent=1.0)

    with torch.no_grad():
        center_count = max(int(num_points * 0.50), 1)
        corona_count = max(int(num_points * 0.28), 1)
        ray_count = max(num_points - center_count - corona_count, 1)

        golden = math.pi * (3.0 - math.sqrt(5.0))

        center_idx = torch.arange(center_count, device=device, dtype=torch.float32)
        center_theta = center_idx * golden
        center_radius = 0.19 * torch.sqrt((center_idx + 0.5) / center_count)
        center_x = center_radius * torch.cos(center_theta)
        center_y = 0.92 * center_radius * torch.sin(center_theta)
        center_z = 1.34 + 0.06 * (1.0 - center_radius / 0.19) + 0.025 * torch.sin(4.0 * center_theta)
        center_xyz = torch.stack([center_x, center_y, center_z], dim=-1)
        center_mix = (center_radius / 0.19).clamp(0.0, 1.0).unsqueeze(-1)
        center_colors = (
            torch.tensor([1.00, 0.96, 0.72], device=device).view(1, 3) * (1.0 - center_mix)
            + torch.tensor([1.00, 0.74, 0.28], device=device).view(1, 3) * center_mix
        )
        center_scales = torch.full((center_count, 3), math.log(0.018), device=device)
        center_opacities = torch.full((center_count, 1), 2.75, device=device)

        corona_theta = torch.linspace(0.0, 2.0 * math.pi, corona_count, device=device)
        corona_radius = 0.25 + 0.015 * torch.sin(8.0 * corona_theta) + 0.012 * torch.cos(5.0 * corona_theta)
        corona_x = corona_radius * torch.cos(corona_theta)
        corona_y = 0.94 * corona_radius * torch.sin(corona_theta)
        corona_z = 1.31 + 0.04 * torch.cos(3.0 * corona_theta)
        corona_xyz = torch.stack([corona_x, corona_y, corona_z], dim=-1)
        corona_mix = ((torch.sin(corona_theta * 6.0) + 1.0) * 0.5).unsqueeze(-1)
        corona_colors = (
            torch.tensor([1.00, 0.84, 0.30], device=device).view(1, 3) * (1.0 - corona_mix)
            + torch.tensor([1.00, 0.53, 0.18], device=device).view(1, 3) * corona_mix
        )
        corona_scales = torch.full((corona_count, 3), math.log(0.020), device=device)
        corona_opacities = torch.full((corona_count, 1), 2.45, device=device)

        rays_per_spoke = max(ray_count // 12, 1)
        spoke_count = max(ray_count // rays_per_spoke, 1)
        spoke_ids = torch.arange(spoke_count, device=device, dtype=torch.float32)
        sample_ids = torch.arange(rays_per_spoke, device=device, dtype=torch.float32)
        spoke_theta = 2.0 * math.pi * spoke_ids / spoke_count
        sample_t = (sample_ids + 0.5) / rays_per_spoke
        ray_theta = spoke_theta[:, None] + 0.04 * torch.sin(5.0 * sample_t[None, :] + spoke_theta[:, None])
        ray_radius = 0.28 + 0.20 * sample_t[None, :] + 0.02 * torch.cos(3.0 * spoke_theta[:, None])
        ray_x = ray_radius * torch.cos(ray_theta)
        ray_y = 0.95 * ray_radius * torch.sin(ray_theta)
        ray_z = 1.24 - 0.04 * sample_t[None, :] + 0.02 * torch.cos(2.0 * spoke_theta[:, None])
        ray_xyz = torch.stack([ray_x, ray_y, ray_z], dim=-1).reshape(-1, 3)
        ray_colors = torch.stack(
            [
                torch.ones_like(ray_radius),
                0.72 - 0.18 * sample_t[None, :].expand_as(ray_radius),
                0.26 - 0.10 * sample_t[None, :].expand_as(ray_radius),
            ],
            dim=-1,
        ).reshape(-1, 3)
        ray_scales = torch.full((ray_xyz.shape[0], 3), math.log(0.014), device=device)
        ray_opacities = torch.full((ray_xyz.shape[0], 1), 2.10, device=device)

        xyz = torch.cat([center_xyz, corona_xyz, ray_xyz], dim=0)
        colors = torch.cat([center_colors, corona_colors, ray_colors], dim=0)
        scales = torch.cat([center_scales, corona_scales, ray_scales], dim=0)
        opacities = torch.cat([center_opacities, corona_opacities, ray_opacities], dim=0)

        if xyz.shape[0] < num_points:
            pad = num_points - xyz.shape[0]
            xyz = torch.cat([xyz, xyz[:pad]], dim=0)
            colors = torch.cat([colors, colors[:pad]], dim=0)
            scales = torch.cat([scales, scales[:pad]], dim=0)
            opacities = torch.cat([opacities, opacities[:pad]], dim=0)
        else:
            xyz = xyz[:num_points]
            colors = colors[:num_points]
            scales = scales[:num_points]
            opacities = opacities[:num_points]

        model._xyz.copy_(xyz)
        model._features_dc.copy_(torch.logit(colors.clamp(1e-4, 1.0 - 1e-4)).unsqueeze(1))
        model._features_rest.zero_()
        model._scaling.copy_(scales)
        model._rotation.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).expand_as(model._rotation))
        model._opacity.copy_(opacities)

    return model


def render_demo(config: TrainingConfig, backend: str, output_path: str, num_points: int) -> Path:
    device = torch.device("cuda" if config.device == "cuda" and torch.cuda.is_available() else "cpu")
    camera = build_demo_camera(config.image_width, device)
    gaussians = build_demo_gaussians(config, num_points=num_points, device=device)
    renderer = GaussianRenderer(tile_size=config.tile_size, raster_backend=backend)

    settings = RenderSettings(
        image_height=config.image_height,
        image_width=config.image_width,
        bg_color=torch.tensor([0.99, 0.985, 0.97], device=device),
        raster_backend=backend,
    )
    result = renderer.render(camera, gaussians, settings)
    IOUtils.save_image(result["image"], output_path)
    return Path(output_path)


def benchmark_renderer(config: TrainingConfig, backend: str, num_points: int, iterations: int) -> float:
    device = torch.device("cuda" if config.device == "cuda" and torch.cuda.is_available() else "cpu")
    camera = build_demo_camera(config.image_width, device)
    gaussians = build_demo_gaussians(config, num_points=num_points, device=device)
    renderer = GaussianRenderer(tile_size=config.tile_size, raster_backend=backend)

    settings = RenderSettings(
        image_height=config.image_height,
        image_width=config.image_width,
        bg_color=torch.tensor([0.99, 0.985, 0.97], device=device),
        raster_backend=backend,
    )

    for _ in range(5):
        renderer.render(camera, gaussians, settings)

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        renderer.render(camera, gaussians, settings)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return elapsed * 1000.0 / iterations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="mini-3dgs demo runner")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config.")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "torch", "triton"])
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--num-points", type=int, default=384)
    parser.add_argument("--output", type=str, default="output/demo.png")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--benchmark-iters", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ConfigManager.load_from_yaml(args.config) if args.config else ConfigManager.get_default_config()
    config.image_height = args.image_size
    config.image_width = args.image_size
    config.renderer_backend = args.backend

    output_path = render_demo(config, backend=args.backend, output_path=args.output, num_points=args.num_points)
    print(f"saved demo render to {output_path}")

    if args.benchmark:
        avg_ms = benchmark_renderer(
            config,
            backend=args.backend,
            num_points=args.num_points,
            iterations=args.benchmark_iters,
        )
        print(f"backend={args.backend} average render time: {avg_ms:.3f} ms")


if __name__ == "__main__":
    main()
