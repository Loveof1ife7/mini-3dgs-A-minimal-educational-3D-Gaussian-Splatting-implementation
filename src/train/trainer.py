from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional

import torch

from config.config import TrainingConfig
from src.core.camera import Camera
from src.core.gaussian_model import GaussianModel
from src.core.loss import GaussianLoss
from src.core.optimizer import GaussianOptimizer
from src.core.renderer import GaussianRenderer, RenderSettings
from src.utils.io_utils import IOUtils


class GaussianTrainer:
    """A compact trainer suitable for the demo pipeline."""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.gaussians = GaussianModel(config).to(self._device())
        self.renderer = GaussianRenderer(tile_size=config.tile_size, raster_backend=config.renderer_backend)
        self.optimizer = GaussianOptimizer(self.gaussians, config)
        self.loss_fn = GaussianLoss()

        self.train_cameras: List[Camera] = []
        self.test_cameras: List[Camera] = []
        self.iteration: int = 0
        self.scene_extent: float = 1.0

    def setup(
        self,
        train_cameras: Optional[List[Camera]] = None,
        test_cameras: Optional[List[Camera]] = None,
        point_cloud_path: Optional[str] = None,
        num_random_points: int = 512,
    ) -> None:
        self.train_cameras = train_cameras or []
        self.test_cameras = test_cameras or []

        if point_cloud_path:
            self.gaussians.create_from_pcd(point_cloud_path)
        else:
            self.gaussians.create_from_random(num_random_points, scene_extent=1.0)

        self.scene_extent = self.get_scene_extent()
        self.optimizer.setup_optimizer()

    def train(self, iterations: Optional[int] = None) -> List[Dict[str, float]]:
        if not self.train_cameras:
            raise ValueError("No training cameras available.")

        steps = iterations or self.config.iterations
        history: List[Dict[str, float]] = []
        for _ in range(steps):
            camera = random.choice(self.train_cameras)
            logs = self.train_step(camera)
            history.append(logs)
        return history

    def train_step(self, camera: Camera) -> Dict[str, float]:
        if camera.image is None:
            raise ValueError("Training camera is missing a target image.")

        self.iteration += 1
        self.optimizer.zero_grad()
        self.optimizer.update_learning_rate(self.iteration)

        settings = RenderSettings(
            image_height=self.config.image_height,
            image_width=self.config.image_width,
            bg_color=torch.zeros(3, device=self._device()),
            raster_backend=self.config.renderer_backend,
        )
        rendered = self.renderer.render(camera, self.gaussians, settings)["image"].unsqueeze(0)
        target = camera.image.to(self._device()).unsqueeze(0)

        loss, logs = self.loss_fn(rendered, target)
        loss.backward()
        self.optimizer.step()
        self.optimizer.densify_and_prune(self.iteration, self.scene_extent)
        return logs

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        if not self.test_cameras:
            return {"total_loss": 0.0}

        losses = []
        settings = RenderSettings(
            image_height=self.config.image_height,
            image_width=self.config.image_width,
            bg_color=torch.zeros(3, device=self._device()),
            raster_backend=self.config.renderer_backend,
        )
        for camera in self.test_cameras:
            if camera.image is None:
                continue
            rendered = self.renderer.render(camera, self.gaussians, settings)["image"].unsqueeze(0)
            target = camera.image.to(self._device()).unsqueeze(0)
            loss, _ = self.loss_fn(rendered, target)
            losses.append(float(loss.detach().cpu()))

        return {"total_loss": sum(losses) / max(len(losses), 1)}

    def save_checkpoint(self, iteration: Optional[int] = None) -> Path:
        step = self.iteration if iteration is None else iteration
        output_dir = Path(self.config.output_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output_dir / f"checkpoint_{step:06d}.pt"
        torch.save(
            {
                "iteration": step,
                "config": self.config.__dict__,
                "model": self.gaussians.state_dict(),
            },
            checkpoint_path,
        )
        return checkpoint_path

    def load_checkpoint(self, path: str) -> None:
        state = torch.load(path, map_location=self._device())
        self.gaussians.load_state_dict(state["model"])
        self.iteration = int(state.get("iteration", 0))

    def get_scene_extent(self) -> float:
        if self.gaussians.get_num_points() == 0:
            return 1.0

        xyz = self.gaussians.get_xyz.detach()
        extent = (xyz.max(dim=0).values - xyz.min(dim=0).values).mean().item()
        return max(extent, 1e-3)

    def render_preview(self, camera: Camera, output_path: str) -> None:
        settings = RenderSettings(
            image_height=self.config.image_height,
            image_width=self.config.image_width,
            bg_color=torch.zeros(3, device=self._device()),
            raster_backend=self.config.renderer_backend,
        )
        image = self.renderer.render(camera, self.gaussians, settings)["image"]
        IOUtils.save_image(image, output_path)

    def _device(self) -> torch.device:
        if self.config.device == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
