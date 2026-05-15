from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSIMLoss(nn.Module):
    """A compact SSIM-based dissimilarity loss."""

    def __init__(self, window_size: int = 11):
        super().__init__()
        self.window_size = window_size
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        kernel = self._build_kernel(pred.device, pred.dtype, pred.shape[1])

        mu_x = self._blur(pred, kernel)
        mu_y = self._blur(target, kernel)

        sigma_x = self._blur(pred * pred, kernel) - mu_x.square()
        sigma_y = self._blur(target * target, kernel) - mu_y.square()
        sigma_xy = self._blur(pred * target, kernel) - (mu_x * mu_y)

        numerator = (2 * mu_x * mu_y + self.C1) * (2 * sigma_xy + self.C2)
        denominator = (mu_x.square() + mu_y.square() + self.C1) * (sigma_x + sigma_y + self.C2)
        ssim_map = (numerator / denominator.clamp_min(1e-8)).clamp(0.0, 1.0)
        return 1.0 - ssim_map.mean()

    def _build_kernel(self, device: torch.device, dtype: torch.dtype, channels: int) -> torch.Tensor:
        coords = torch.arange(self.window_size, device=device, dtype=dtype) - (self.window_size - 1) * 0.5
        sigma = max(self.window_size / 6.0, 1e-3)
        kernel_1d = torch.exp(-(coords.square()) / (2.0 * sigma * sigma))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = torch.outer(kernel_1d, kernel_1d)
        return kernel_2d.view(1, 1, self.window_size, self.window_size).repeat(channels, 1, 1, 1)

    def _blur(self, image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        padding = self.window_size // 2
        return F.conv2d(image, kernel, padding=padding, groups=image.shape[1])


class GaussianLoss(nn.Module):
    def __init__(self, lambda_dssim: float = 0.2):
        super().__init__()
        self.lambda_dssim = lambda_dssim
        self.ssim_loss = SSIMLoss()

    def forward(self, rendered: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        l1 = (rendered - target).abs().mean()
        dssim = self.ssim_loss(rendered, target)
        total = (1.0 - self.lambda_dssim) * l1 + self.lambda_dssim * dssim
        return total, {
            "l1": float(l1.detach().cpu()),
            "dssim": float(dssim.detach().cpu()),
            "total_loss": float(total.detach().cpu()),
        }
