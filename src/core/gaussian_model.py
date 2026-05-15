from __future__ import annotations

import math
from typing import Iterable, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import TrainingConfig
from src.utils.io_utils import IOUtils
from src.utils.math_utils import MathUtils


class GaussianModel(nn.Module):
    """Minimal trainable Gaussian field."""

    def __init__(self, config: TrainingConfig):
        super().__init__()
        self.config = config
        self.max_sh_degree = 3

        self._xyz = nn.Parameter(torch.empty(0, 3))
        self._features_dc = nn.Parameter(torch.empty(0, 1, 3))
        self._features_rest = nn.Parameter(torch.empty(0, 15, 3))
        self._scaling = nn.Parameter(torch.empty(0, 3))
        self._rotation = nn.Parameter(torch.empty(0, 4))
        self._opacity = nn.Parameter(torch.empty(0, 1))

        self.register_buffer("xyz_gradient_accum", torch.zeros(0, 3))
        self.register_buffer("denom", torch.zeros(0, 1))
        self.register_buffer("max_radii2D", torch.zeros(0))

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.opacity_activation = torch.sigmoid
        self.rotation_activation = lambda q: F.normalize(q, dim=-1)

    @torch.no_grad()
    def create_from_pcd(self, pcd_path: str, spatial_lr_scale: float = 1.0) -> None:
        points, colors = IOUtils.load_pcd(pcd_path)
        if points.size == 0:
            raise ValueError(f"No points found in `{pcd_path}`.")

        device = self._infer_device()
        xyz = torch.from_numpy(points).to(device=device, dtype=torch.float32)

        if colors is None:
            colors = np.ones((points.shape[0], 3), dtype=np.float32)
        colors_t = torch.from_numpy(colors).to(device=device, dtype=torch.float32)

        extent = (xyz.max(dim=0).values - xyz.min(dim=0).values).mean().item()
        base_scale = 0.01 * max(extent, 1e-2) * spatial_lr_scale

        self._set_parameters(
            xyz=xyz,
            features_dc=colors_t[:, None, :].contiguous(),
            features_rest=torch.zeros(points.shape[0], 15, 3, device=device),
            scaling=torch.full((points.shape[0], 3), math.log(base_scale), device=device),
            rotation=F.normalize(torch.randn(points.shape[0], 4, device=device), dim=-1),
            opacity=torch.full((points.shape[0], 1), -2.0, device=device),
        )

    @torch.no_grad()
    def create_from_random(self, num_points: int, scene_extent: float = 1.0) -> None:
        device = self._infer_device()
        xyz = (torch.rand(num_points, 3, device=device) - 0.5) * (2.0 * scene_extent)
        self._set_parameters(
            xyz=xyz,
            features_dc=torch.rand(num_points, 1, 3, device=device),
            features_rest=torch.zeros(num_points, 15, 3, device=device),
            scaling=torch.full((num_points, 3), math.log(0.02 * scene_extent), device=device),
            rotation=F.normalize(torch.randn(num_points, 4, device=device), dim=-1),
            opacity=torch.full((num_points, 1), -2.0, device=device),
        )

    @property
    def get_xyz(self) -> torch.Tensor:
        return self._xyz

    @property
    def get_features(self) -> torch.Tensor:
        if self._features_rest.numel() == 0:
            return self._features_dc
        return torch.cat([self._features_dc, self._features_rest], dim=1)

    @property
    def get_scaling(self) -> torch.Tensor:
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self) -> torch.Tensor:
        return self.rotation_activation(self._rotation)

    @property
    def get_opacity(self) -> torch.Tensor:
        return self.opacity_activation(self._opacity)

    @property
    def get_covariance(self) -> torch.Tensor:
        return MathUtils.build_covariance_3d(self.get_scaling, self.get_rotation)

    def get_parameters(self) -> List[nn.Parameter]:
        return [self._xyz, self._features_dc, self._features_rest, self._scaling, self._rotation, self._opacity]

    @torch.no_grad()
    def density_and_split(self, grad_threshold: float, scene_extent: float) -> None:
        if self._xyz.grad is None or self.get_num_points() == 0:
            return

        size = self.get_scaling.mean(dim=-1)
        grad = self._xyz.grad.norm(dim=-1)
        mask = (grad > grad_threshold) & (size > 0.03 * scene_extent)
        if not torch.any(mask):
            return

        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        xyz = self._xyz.data[idx]
        scale = self.get_scaling.data[idx]
        rot = self.get_rotation.data[idx]
        dir_vec = MathUtils.build_rotation_matrix(rot)[:, :, 0]
        offset = dir_vec * (scale.mean(dim=-1, keepdim=True) * 0.5)

        new_xyz = torch.cat([xyz - offset, xyz + offset], dim=0)
        new_feat_dc = self._features_dc.data[idx].repeat(2, 1, 1)
        new_feat_rest = self._features_rest.data[idx].repeat(2, 1, 1)
        new_scale = torch.log(scale * 0.75).repeat(2, 1)
        new_rot = rot.repeat(2, 1)
        new_opacity = self._opacity.data[idx].repeat(2, 1)

        self.prune_points(~mask)
        self._append_points(new_xyz, new_feat_dc, new_feat_rest, new_scale, new_rot, new_opacity)

    @torch.no_grad()
    def density_and_clone(self, grad_threshold: float, scene_extent: float) -> None:
        if self._xyz.grad is None or self.get_num_points() == 0:
            return

        size = self.get_scaling.mean(dim=-1)
        grad = self._xyz.grad.norm(dim=-1)
        mask = (grad > grad_threshold) & (size < 0.01 * scene_extent)
        if not torch.any(mask):
            return

        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        jitter = torch.randn_like(self._xyz.data[idx]) * (self.get_scaling.data[idx].mean(dim=-1, keepdim=True) * 0.5)
        self._append_points(
            xyz=self._xyz.data[idx] + jitter,
            fdc=self._features_dc.data[idx],
            frest=self._features_rest.data[idx],
            scaling_log=self._scaling.data[idx],
            rot=self._rotation.data[idx],
            op=self._opacity.data[idx],
        )

    @torch.no_grad()
    def prune_points(self, mask: torch.Tensor) -> None:
        if mask.dtype != torch.bool:
            raise ValueError("mask must be a boolean tensor.")

        self._xyz = nn.Parameter(self._xyz.data[mask])
        self._features_dc = nn.Parameter(self._features_dc.data[mask])
        self._features_rest = nn.Parameter(self._features_rest.data[mask])
        self._scaling = nn.Parameter(self._scaling.data[mask])
        self._rotation = nn.Parameter(self._rotation.data[mask])
        self._opacity = nn.Parameter(self._opacity.data[mask])
        self._reset_aux_buffers()

    def compute_3d_covariance(self) -> torch.Tensor:
        return MathUtils.build_covariance_3d(self.get_scaling, self.get_rotation)

    def get_num_points(self) -> int:
        return int(self._xyz.shape[0])

    @torch.no_grad()
    def reset_opacity(self, new_opacity: float = 0.01) -> None:
        value = float(min(max(new_opacity, 1e-4), 1.0 - 1e-4))
        tensor_value = torch.full_like(self._opacity.data, value)
        self._opacity.data.copy_(self.inverse_sigmoid(tensor_value))

    @staticmethod
    def inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
        return torch.log(x / (1.0 - x))

    def _infer_device(self) -> torch.device:
        for parameter in self.parameters():
            return parameter.device
        return torch.device(self.config.device if torch.cuda.is_available() else "cpu")

    def _set_parameters(
        self,
        xyz: torch.Tensor,
        features_dc: torch.Tensor,
        features_rest: torch.Tensor,
        scaling: torch.Tensor,
        rotation: torch.Tensor,
        opacity: torch.Tensor,
    ) -> None:
        self._xyz = nn.Parameter(xyz)
        self._features_dc = nn.Parameter(features_dc)
        self._features_rest = nn.Parameter(features_rest)
        self._scaling = nn.Parameter(scaling)
        self._rotation = nn.Parameter(rotation)
        self._opacity = nn.Parameter(opacity)
        self._reset_aux_buffers()

    def _reset_aux_buffers(self) -> None:
        device = self._xyz.device
        self.xyz_gradient_accum = torch.zeros_like(self._xyz.data, device=device)
        self.denom = torch.zeros((self._xyz.shape[0], 1), dtype=self._xyz.dtype, device=device)
        self.max_radii2D = torch.zeros((self._xyz.shape[0],), dtype=self._xyz.dtype, device=device)

    def _append_points(
        self,
        xyz: torch.Tensor,
        fdc: torch.Tensor,
        frest: torch.Tensor,
        scaling_log: torch.Tensor,
        rot: torch.Tensor,
        op: torch.Tensor,
    ) -> None:
        self._xyz = nn.Parameter(torch.cat([self._xyz.data, xyz], dim=0))
        self._features_dc = nn.Parameter(torch.cat([self._features_dc.data, fdc], dim=0))
        self._features_rest = nn.Parameter(torch.cat([self._features_rest.data, frest], dim=0))
        self._scaling = nn.Parameter(torch.cat([self._scaling.data, scaling_log], dim=0))
        self._rotation = nn.Parameter(torch.cat([self._rotation.data, rot], dim=0))
        self._opacity = nn.Parameter(torch.cat([self._opacity.data, op], dim=0))
        self._reset_aux_buffers()
