from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch


class Camera:
    """Lightweight pinhole camera used by the demo renderer."""

    def __init__(
        self,
        uid: int,
        R: np.ndarray,
        T: np.ndarray,
        FoVx: float,
        FoVy: float,
        image: Optional[torch.Tensor],
        image_name: str,
        width: int,
        height: int,
    ) -> None:
        self._uid = uid
        self._R = torch.as_tensor(R, dtype=torch.float32)
        self._T = torch.as_tensor(T, dtype=torch.float32).view(3)
        self._FoVx = float(FoVx)
        self._FoVy = float(FoVy)
        self._image = image
        self._image_name = image_name
        self._width = int(width)
        self._height = int(height)
        self._wv: Optional[torch.Tensor] = None
        self._proj: Optional[torch.Tensor] = None

    @property
    def image(self) -> Optional[torch.Tensor]:
        return self._image

    @property
    def image_name(self) -> str:
        return self._image_name

    def world_view_transform(self) -> torch.Tensor:
        if self._wv is None:
            self._wv = CameraUtils.build_world_view_matrix(
                self._R.cpu().numpy(),
                self._T.cpu().numpy(),
                from_c2w=True,
                dtype=torch.float32,
            )
        return self._wv

    def projection_matrix(self) -> torch.Tensor:
        if self._proj is None:
            self._proj = CameraUtils.build_projection_matrix_v1(
                znear=0.1,
                zfar=1000.0,
                fovX=self._FoVx,
                fovY=self._FoVy,
            )
        return self._proj

    @property
    def full_proj_transform(self) -> torch.Tensor:
        return self.projection_matrix() @ self.world_view_transform()

    @property
    def camera_center(self) -> torch.Tensor:
        return self._T.clone()


class CameraUtils:
    """Camera math helpers."""

    @staticmethod
    def build_world_view_matrix(
        R_np: np.ndarray,
        T_np: np.ndarray,
        from_c2w: bool,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        R = torch.as_tensor(R_np, dtype=dtype or torch.float32, device=device)
        T = torch.as_tensor(T_np, dtype=dtype or torch.float32, device=device).view(3, 1)

        if R.shape != (3, 3):
            raise ValueError(f"Expected R to have shape [3, 3], got {tuple(R.shape)}.")

        if from_c2w:
            R_wc = R.transpose(0, 1)
            t_wc = -(R_wc @ T).flatten()
        else:
            R_wc = R
            t_wc = T.flatten()

        view = torch.eye(4, dtype=R.dtype, device=R.device)
        view[:3, :3] = R_wc
        view[:3, 3] = t_wc
        return view

    @staticmethod
    def build_projection_matrix_v1(
        znear: float,
        zfar: float,
        fovX: float,
        fovY: float,
    ) -> torch.Tensor:
        tan_half_fovx = max(math.tan(fovX * 0.5), 1e-6)
        tan_half_fovy = max(math.tan(fovY * 0.5), 1e-6)

        scale_x = 1.0 / tan_half_fovx
        scale_y = 1.0 / tan_half_fovy
        z_a = -(zfar + znear) / (zfar - znear)
        z_b = -(2.0 * zfar * znear) / (zfar - znear)

        return torch.tensor(
            [
                [scale_x, 0.0, 0.0, 0.0],
                [0.0, scale_y, 0.0, 0.0],
                [0.0, 0.0, z_a, z_b],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=torch.float32,
        )

    @staticmethod
    def build_projection_matrix_v2(
        znear: float,
        zfar: float,
        fovX: float,
        fovY: float,
        width: int,
        height: int,
    ) -> torch.Tensor:
        focal_x = (width * 0.5) / max(math.tan(fovX * 0.5), 1e-6)
        focal_y = (height * 0.5) / max(math.tan(fovY * 0.5), 1e-6)

        proj = torch.zeros((4, 4), dtype=torch.float32)
        proj[0, 0] = 2.0 * focal_x / width
        proj[1, 1] = 2.0 * focal_y / height
        proj[2, 2] = -(zfar + znear) / (zfar - znear)
        proj[2, 3] = -(2.0 * zfar * znear) / (zfar - znear)
        proj[3, 2] = -1.0
        return proj

    @staticmethod
    def build_projection_matrix(
        znear: float,
        zfar: float,
        fovX: float,
        fovY: float,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> torch.Tensor:
        if width is None or height is None:
            return CameraUtils.build_projection_matrix_v1(znear, zfar, fovX, fovY)
        return CameraUtils.build_projection_matrix_v2(znear, zfar, fovX, fovY, width, height)

    @staticmethod
    def project_points_3d_to_2d(points_3d: torch.Tensor, camera: Camera) -> torch.Tensor:
        if points_3d.ndim != 2 or points_3d.shape[-1] != 3:
            raise ValueError("points_3d must have shape [N, 3].")

        ones = torch.ones((points_3d.shape[0], 1), device=points_3d.device, dtype=points_3d.dtype)
        points_h = torch.cat([points_3d, ones], dim=-1)

        view = camera.world_view_transform().to(device=points_3d.device, dtype=points_3d.dtype)
        proj = camera.projection_matrix().to(device=points_3d.device, dtype=points_3d.dtype)

        clip = (proj @ view @ points_h.t()).t()
        ndc = clip[:, :3] / clip[:, 3:].clamp_min(1e-8)
        return ndc[:, :2]
