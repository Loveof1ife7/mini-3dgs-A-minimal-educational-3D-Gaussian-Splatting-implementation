from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


class MathUtils:
    """Small math helpers used by the minimal 3DGS implementation."""

    @staticmethod
    def build_rotation_matrix(quaternion: torch.Tensor) -> torch.Tensor:
        """Convert `[N, 4]` quaternions in `[w, x, y, z]` order to `[N, 3, 3]`."""
        q = F.normalize(quaternion, dim=-1)
        w, x, y, z = q.unbind(-1)

        ww, xx, yy, zz = w * w, x * x, y * y, z * z
        wx, wy, wz = w * x, w * y, w * z
        xy, xz, yz = x * y, x * z, y * z

        return torch.stack(
            [
                1 - 2 * (yy + zz),
                2 * (xy - wz),
                2 * (xz + wy),
                2 * (xy + wz),
                1 - 2 * (xx + zz),
                2 * (yz - wx),
                2 * (xz - wy),
                2 * (yz + wx),
                1 - 2 * (xx + yy),
            ],
            dim=-1,
        ).view(-1, 3, 3)

    @staticmethod
    def build_covariance_3d(scaling: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
        """Build `R * diag(sigma^2) * R^T` from scaling and either quaternions or matrices."""
        if rotation.ndim == 2 and rotation.shape[-1] == 4:
            rotation_matrix = MathUtils.build_rotation_matrix(rotation)
        else:
            rotation_matrix = rotation

        diag = torch.diag_embed(scaling.square())
        return rotation_matrix @ diag @ rotation_matrix.transpose(-1, -2)

    @staticmethod
    def project_covariance_2d(
        cov3d: torch.Tensor,
        jacobian: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Project `[N, 3, 3]` covariance to screen space with `[N, 2, 3]` Jacobians."""
        cov2d = jacobian @ cov3d @ jacobian.transpose(-1, -2)
        eye = torch.eye(2, device=cov2d.device, dtype=cov2d.dtype).unsqueeze(0)
        return cov2d + eye * eps

    @staticmethod
    def spherical_harmonics_eval(
        degree: int,
        dirs: torch.Tensor,
        coeffs: torch.Tensor,
        fallback: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluate a minimal SH model. Degree 0 returns DC; higher degrees fall back to DC."""
        del dirs
        del fallback
        if degree < 0:
            raise ValueError("degree must be >= 0")
        return coeffs[:, 0]
