from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from .camera import Camera
from .gaussian_model import GaussianModel

try:  # pragma: no cover - runtime optional
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def _rasterize_tiles_torch(
    tile_ranges: torch.Tensor,
    point_list: torch.Tensor,
    means2D: torch.Tensor,
    conic_opacity: torch.Tensor,
    depths: torch.Tensor,
    colors: torch.Tensor,
    bg: torch.Tensor,
    image_height: int,
    image_width: int,
    tile_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = means2D.device
    dtype = means2D.dtype

    tiles_x = math.ceil(image_width / tile_size)
    out_rgb = bg.expand(3, image_height, image_width).clone()
    out_alpha = torch.zeros((1, image_height, image_width), device=device, dtype=dtype)
    out_depth = torch.zeros((1, image_height, image_width), device=device, dtype=dtype)

    bg_flat = bg.view(3, 1).to(dtype=dtype)
    final_T = torch.ones((image_height * image_width,), device=device, dtype=dtype)
    n_contrib = torch.zeros((image_height * image_width,), device=device, dtype=torch.int32)
    num_tiles = int(tile_ranges.numel() - 1)

    for tid in range(num_tiles):
        start = int(tile_ranges[tid].item())
        end = int(tile_ranges[tid + 1].item())
        if start == end:
            continue

        gaussian_ids = point_list[start:end]
        tx = tid % tiles_x
        ty = tid // tiles_x

        x0 = tx * tile_size
        x1 = min(x0 + tile_size, image_width)
        y0 = ty * tile_size
        y1 = min(y0 + tile_size, image_height)

        xs = torch.arange(x0, x1, device=device, dtype=dtype)
        ys = torch.arange(y0, y1, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        px = grid_x.reshape(-1)
        py = grid_y.reshape(-1)
        flat_idx = (py.to(torch.int64) * image_width + px.to(torch.int64)).to(torch.long)

        tile_means = means2D[gaussian_ids]
        tile_conic_opacity = conic_opacity[gaussian_ids]
        tile_depths = depths[gaussian_ids]
        tile_colors = colors[gaussian_ids]

        dx = px.unsqueeze(0) - tile_means[:, 0:1]
        dy = py.unsqueeze(0) - tile_means[:, 1:2]

        q00 = tile_conic_opacity[:, 0:1]
        q01 = tile_conic_opacity[:, 1:2]
        q11 = tile_conic_opacity[:, 2:3]
        tile_opacities = tile_conic_opacity[:, 3:4]

        power = -0.5 * (dx.square() * q00 + dy.square() * q11) - dx * dy * q01
        weights = torch.exp(power).clamp(0.0, 1.0)
        alpha = (tile_opacities * weights).clamp(0.0, 0.999)
        alpha = torch.where(weights > 1e-5, alpha, torch.zeros_like(alpha))
        alpha = torch.where(alpha >= (1.0 / 255.0), alpha, torch.zeros_like(alpha))

        one_minus_alpha = (1.0 - alpha).clamp_min(1e-6)
        prefix = torch.cat(
            [torch.ones((1, alpha.shape[1]), device=device, dtype=dtype), one_minus_alpha[:-1]],
            dim=0,
        )
        transmittance = torch.cumprod(prefix, dim=0)
        contrib = transmittance * alpha

        tile_alpha = contrib.sum(dim=0)
        tile_rgb = torch.einsum("kp,kc->cp", contrib, tile_colors)
        tile_rgb = tile_rgb + bg_flat * (1.0 - tile_alpha).unsqueeze(0)
        tile_final_T = (1.0 - tile_alpha).clamp(0.0, 1.0)

        tile_depth_num = torch.einsum("kp,k->p", contrib, tile_depths)
        tile_depth = torch.where(
            tile_alpha > 1e-6,
            tile_depth_num / tile_alpha.clamp_min(1e-6),
            torch.zeros_like(tile_alpha),
        )

        tile_h = y1 - y0
        tile_w = x1 - x0
        out_rgb[:, y0:y1, x0:x1] = tile_rgb.view(3, tile_h, tile_w)
        out_alpha[:, y0:y1, x0:x1] = tile_alpha.view(1, tile_h, tile_w)
        out_depth[:, y0:y1, x0:x1] = tile_depth.view(1, tile_h, tile_w)
        final_T[flat_idx] = tile_final_T
        contributor_ids = torch.arange(1, contrib.shape[0] + 1, device=device, dtype=torch.int32).unsqueeze(1)
        n_contrib[flat_idx] = (contributor_ids * (contrib > 0).to(torch.int32)).amax(dim=0)

    return (
        out_rgb.clamp(0.0, 1.0),
        out_alpha.clamp(0.0, 1.0),
        out_depth,
        final_T.view(1, image_height, image_width),
        n_contrib.view(1, image_height, image_width),
    )


if TRITON_AVAILABLE:  # pragma: no cover - exercised only on CUDA runtime

    @triton.jit
    def _tile_rasterize_kernel(
        means_ptr,
        conic_opacity_ptr,
        depths_ptr,
        colors_ptr,
        point_list_ptr,
        tile_ranges_ptr,
        out_r_ptr,
        out_g_ptr,
        out_b_ptr,
        out_a_ptr,
        out_d_ptr,
        final_t_ptr,
        n_contrib_ptr,
        image_height,
        image_width,
        tiles_x,
        bg0,
        bg1,
        bg2,
        MAX_SPLATS: tl.constexpr,
        TILE_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        lanes = tl.arange(0, BLOCK_SIZE)

        px = (pid % tiles_x) * TILE_SIZE + (lanes % TILE_SIZE)
        py = (pid // tiles_x) * TILE_SIZE + (lanes // TILE_SIZE)
        valid = (px < image_width) & (py < image_height)
        flat = py * image_width + px

        rgb_r = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        rgb_g = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        rgb_b = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        alpha = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        depth = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        last_contributor = tl.zeros([BLOCK_SIZE], dtype=tl.int32)

        start = tl.load(tile_ranges_ptr + pid)
        end = tl.load(tile_ranges_ptr + pid + 1)
        count = end - start

        px_f = px.to(tl.float32)
        py_f = py.to(tl.float32)

        for idx in range(MAX_SPLATS):
            active = idx < count
            gid = tl.load(point_list_ptr + start + idx, mask=active, other=0)

            mx = tl.load(means_ptr + gid * 2 + 0, mask=active, other=0.0)
            my = tl.load(means_ptr + gid * 2 + 1, mask=active, other=0.0)

            q00 = tl.load(conic_opacity_ptr + gid * 4 + 0, mask=active, other=0.0)
            q01 = tl.load(conic_opacity_ptr + gid * 4 + 1, mask=active, other=0.0)
            q11 = tl.load(conic_opacity_ptr + gid * 4 + 2, mask=active, other=0.0)
            opacity = tl.load(conic_opacity_ptr + gid * 4 + 3, mask=active, other=0.0)

            z = tl.load(depths_ptr + gid, mask=active, other=0.0)
            c0 = tl.load(colors_ptr + gid * 3 + 0, mask=active, other=0.0)
            c1 = tl.load(colors_ptr + gid * 3 + 1, mask=active, other=0.0)
            c2 = tl.load(colors_ptr + gid * 3 + 2, mask=active, other=0.0)

            dx = px_f - mx
            dy = py_f - my
            power = -0.5 * (dx * dx * q00 + dy * dy * q11) - dx * dy * q01
            weight = tl.where(power <= 0.0, tl.minimum(tl.maximum(tl.exp(power), 0.0), 1.0), 0.0)
            alpha_i = tl.where(weight > 1e-5, tl.minimum(tl.maximum(opacity * weight, 0.0), 0.999), 0.0)
            alpha_i = tl.where(alpha_i >= (1.0 / 255.0), alpha_i, 0.0)
            contrib = tl.where(valid, (1.0 - alpha) * alpha_i, 0.0)

            rgb_r += contrib * c0
            rgb_g += contrib * c1
            rgb_b += contrib * c2
            alpha += contrib
            depth += contrib * z
            last_contributor = tl.where(contrib > 0.0, idx + 1, last_contributor)

        inv_alpha = tl.where(alpha > 1e-6, 1.0 / (alpha + 1e-6), 0.0)
        depth = depth * inv_alpha
        final_t = 1.0 - alpha

        rgb_r += final_t * bg0
        rgb_g += final_t * bg1
        rgb_b += final_t * bg2

        tl.store(out_r_ptr + flat, rgb_r, mask=valid)
        tl.store(out_g_ptr + flat, rgb_g, mask=valid)
        tl.store(out_b_ptr + flat, rgb_b, mask=valid)
        tl.store(out_a_ptr + flat, alpha, mask=valid)
        tl.store(out_d_ptr + flat, depth, mask=valid)
        tl.store(final_t_ptr + flat, final_t, mask=valid)
        tl.store(n_contrib_ptr + flat, last_contributor, mask=valid)


def _rasterize_tiles_triton_forward(
    tile_ranges: torch.Tensor,
    point_list: torch.Tensor,
    means2D: torch.Tensor,
    conic_opacity: torch.Tensor,
    depths: torch.Tensor,
    colors: torch.Tensor,
    bg: torch.Tensor,
    image_height: int,
    image_width: int,
    tile_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available.")

    num_tiles = int(tile_ranges.numel() - 1)
    if num_tiles == 0:
        image = bg.expand(3, image_height, image_width).clone()
        alpha = torch.zeros((1, image_height, image_width), device=means2D.device, dtype=means2D.dtype)
        depth = torch.zeros_like(alpha)
        final_t = torch.ones_like(alpha)
        n_contrib = torch.zeros((1, image_height, image_width), device=means2D.device, dtype=torch.int32)
        return image, alpha, depth, final_t, n_contrib

    counts = tile_ranges[1:] - tile_ranges[:-1]
    max_splats = int(counts.max().item()) if counts.numel() > 0 else 0
    if max_splats <= 0:
        image = bg.expand(3, image_height, image_width).clone()
        alpha = torch.zeros((1, image_height, image_width), device=means2D.device, dtype=means2D.dtype)
        depth = torch.zeros_like(alpha)
        final_t = torch.ones_like(alpha)
        n_contrib = torch.zeros((1, image_height, image_width), device=means2D.device, dtype=torch.int32)
        return image, alpha, depth, final_t, n_contrib

    # Large per-tile occupancy makes the demo kernel compile into a very large loop.
    if max_splats > 512:
        return _rasterize_tiles_torch(
            tile_ranges,
            point_list,
            means2D,
            conic_opacity,
            depths,
            colors,
            bg,
            image_height,
            image_width,
            tile_size,
        )

    device = means2D.device
    tiles_x = math.ceil(image_width / tile_size)
    flat_size = image_height * image_width

    out_r = torch.empty(flat_size, device=device, dtype=torch.float32)
    out_g = torch.empty(flat_size, device=device, dtype=torch.float32)
    out_b = torch.empty(flat_size, device=device, dtype=torch.float32)
    out_a = torch.empty(flat_size, device=device, dtype=torch.float32)
    out_d = torch.empty(flat_size, device=device, dtype=torch.float32)
    final_t = torch.empty(flat_size, device=device, dtype=torch.float32)
    n_contrib = torch.empty(flat_size, device=device, dtype=torch.int32)

    grid = (num_tiles,)
    block_size = tile_size * tile_size
    max_splats_pow2 = 1 << (max_splats - 1).bit_length()

    _tile_rasterize_kernel[grid](
        means2D.contiguous(),
        conic_opacity.contiguous(),
        depths.contiguous(),
        colors.contiguous(),
        point_list.contiguous(),
        tile_ranges.contiguous(),
        out_r,
        out_g,
        out_b,
        out_a,
        out_d,
        final_t,
        n_contrib,
        image_height,
        image_width,
        tiles_x,
        float(bg[0, 0, 0].item()),
        float(bg[1, 0, 0].item()),
        float(bg[2, 0, 0].item()),
        MAX_SPLATS=max_splats_pow2,
        TILE_SIZE=tile_size,
        BLOCK_SIZE=block_size,
    )

    image = torch.stack([out_r, out_g, out_b], dim=0).view(3, image_height, image_width).clamp(0.0, 1.0)
    alpha = out_a.view(1, image_height, image_width).clamp(0.0, 1.0)
    depth = out_d.view(1, image_height, image_width)
    return image, alpha, depth, final_t.view(1, image_height, image_width), n_contrib.view(1, image_height, image_width)


class _TritonRasterizeFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means2D: torch.Tensor,
        conic_opacity: torch.Tensor,
        depths: torch.Tensor,
        colors: torch.Tensor,
        point_list: torch.Tensor,
        tile_ranges: torch.Tensor,
        bg: torch.Tensor,
        image_height: int,
        image_width: int,
        tile_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        image, alpha, depth, final_t, n_contrib = _rasterize_tiles_triton_forward(
            tile_ranges,
            point_list,
            means2D,
            conic_opacity,
            depths,
            colors,
            bg,
            image_height,
            image_width,
            tile_size,
        )
        ctx.save_for_backward(means2D, conic_opacity, depths, colors, point_list, tile_ranges, bg)
        ctx.image_height = image_height
        ctx.image_width = image_width
        ctx.tile_size = tile_size
        return image, alpha, depth, final_t, n_contrib

    @staticmethod
    def backward(ctx, grad_image, grad_alpha, grad_depth, grad_final_t, grad_n_contrib):
        del grad_n_contrib
        means2D, conic_opacity, depths, colors, point_list, tile_ranges, bg = ctx.saved_tensors

        needs = [ctx.needs_input_grad[i] for i in (0, 1, 2, 3, 6)]
        differentiable = []
        active_inputs = []

        for tensor, need_grad in zip([means2D, conic_opacity, depths, colors, bg], needs):
            leaf = tensor.detach()
            if need_grad:
                leaf.requires_grad_(True)
                active_inputs.append(leaf)
            differentiable.append(leaf)

        means2D_t, conic_opacity_t, depths_t, colors_t, bg_t = differentiable

        with torch.enable_grad():
            image, alpha, depth, final_t, _ = _rasterize_tiles_torch(
                tile_ranges,
                point_list,
                means2D_t,
                conic_opacity_t,
                depths_t,
                colors_t,
                bg_t,
                ctx.image_height,
                ctx.image_width,
                ctx.tile_size,
            )

        grad_image = torch.zeros_like(image) if grad_image is None else grad_image
        grad_alpha = torch.zeros_like(alpha) if grad_alpha is None else grad_alpha
        grad_depth = torch.zeros_like(depth) if grad_depth is None else grad_depth
        grad_final_t = torch.zeros_like(final_t) if grad_final_t is None else grad_final_t.to(final_t.dtype)

        grads = torch.autograd.grad(
            outputs=(image, alpha, depth, final_t),
            inputs=active_inputs,
            grad_outputs=(grad_image, grad_alpha, grad_depth, grad_final_t),
            allow_unused=True,
        )

        grad_iter = iter(grads)
        mapped = []
        for need_grad in needs:
            mapped.append(next(grad_iter) if need_grad else None)

        grad_means2D, grad_conic_opacity, grad_depths, grad_colors, grad_bg = mapped
        return (
            grad_means2D,
            grad_conic_opacity,
            grad_depths,
            grad_colors,
            None,
            None,
            grad_bg,
            None,
            None,
            None,
        )


@dataclass
class RenderSettings:
    image_height: int
    image_width: int
    bg_color: torch.Tensor
    scale_modifier: float = 1.0
    debug: bool = False
    raster_backend: str = "auto"


class GaussianRenderer:
    """Minimal 3DGS renderer with torch and optional Triton backends."""

    def __init__(self, tile_size: int = 16, radius_min: float = 0.01, radius_max: float = 50.0, raster_backend: str = "auto"):
        self.tile_size = tile_size
        self.radius_min = radius_min
        self.radius_max = radius_max
        self.raster_backend = raster_backend
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def render(
        self,
        camera: Camera,
        gaussians: GaussianModel,
        settings: RenderSettings,
    ) -> Dict[str, torch.Tensor]:
        device = gaussians.get_xyz.device
        H, W = settings.image_height, settings.image_width
        bg = settings.bg_color.to(device=device, dtype=gaussians.get_xyz.dtype).view(3, 1, 1)

        projection = self._project_gaussians_3d_to_2d(camera, gaussians, settings.scale_modifier)
        means2D = projection["means2D"]
        conics = projection["conics"]
        depths = projection["depths"]
        radii = projection["radii"]

        visibility = self._frustum_culling(means2D, depths, radii, settings)
        if int(visibility.sum().item()) == 0:
            tiles_x = math.ceil(W / self.tile_size)
            tiles_y = math.ceil(H / self.tile_size)
            num_tiles = tiles_x * tiles_y
            return {
                "image": bg.repeat(1, H, W),
                "alpha": torch.zeros((1, H, W), device=device, dtype=bg.dtype),
                "depth": torch.zeros((1, H, W), device=device, dtype=bg.dtype),
                "viewspace_points": means2D,
                "visibility_filter": visibility,
                "radii": radii,
                "conics": conics,
                "conic_opacity": torch.zeros((means2D.shape[0], 4), device=device, dtype=bg.dtype),
                "tile_ranges": torch.zeros((num_tiles + 1,), device=device, dtype=torch.int32),
                "point_list": torch.empty(0, device=device, dtype=torch.long),
                "tiles_touched": torch.zeros((means2D.shape[0],), device=device, dtype=torch.int32),
                "final_T": torch.ones((1, H, W), device=device, dtype=bg.dtype),
                "n_contrib": torch.zeros((1, H, W), device=device, dtype=torch.int32),
            }

        sorted_indices = self._sort_gaussians_by_depth(visibility, depths)
        features = gaussians.get_features
        colors = torch.sigmoid(features[:, 0, :]) if features.dim() == 3 else torch.sigmoid(features)
        opacities = gaussians.get_opacity.squeeze(-1)
        conic_opacity = torch.stack(
            [
                conics[:, 0, 0],
                conics[:, 0, 1],
                conics[:, 1, 1],
                opacities,
            ],
            dim=-1,
        )

        tile_ranges, point_list, tiles_touched = self._build_tile_bins(sorted_indices, means2D, depths, radii, H, W, device)
        image, alpha, depth, final_t, n_contrib = self._tile_rasterization(
            tile_ranges=tile_ranges,
            point_list=point_list,
            means2D=means2D,
            conic_opacity=conic_opacity,
            depths=depths,
            colors=colors,
            bg=bg,
            settings=settings,
        )

        return {
            "image": image,
            "alpha": alpha,
            "depth": depth,
            "viewspace_points": means2D,
            "visibility_filter": visibility,
            "radii": radii,
            "conics": conics,
            "conic_opacity": conic_opacity,
            "tile_ranges": tile_ranges,
            "point_list": point_list,
            "tiles_touched": tiles_touched,
            "final_T": final_t,
            "n_contrib": n_contrib,
        }

    def _project_gaussians_3d_to_2d(
        self,
        camera: Camera,
        gaussians: GaussianModel,
        scale_modifier: float,
    ) -> Dict[str, torch.Tensor]:
        xyz_world = gaussians.get_xyz
        device = xyz_world.device
        dtype = xyz_world.dtype
        num_points = xyz_world.shape[0]

        width = int(camera._width)
        height = int(camera._height)
        fx = torch.as_tensor(0.5 * width / math.tan(camera._FoVx * 0.5), dtype=dtype, device=device)
        fy = torch.as_tensor(0.5 * height / math.tan(camera._FoVy * 0.5), dtype=dtype, device=device)
        cx = torch.as_tensor(width * 0.5, dtype=dtype, device=device)
        cy = torch.as_tensor(height * 0.5, dtype=dtype, device=device)

        world_view = self._get_world_view_transform(camera, device=device, dtype=dtype)
        Rv = world_view[:3, :3]
        Tv = world_view[:3, 3]

        xyz_camera = xyz_world @ Rv.t() + Tv
        X, Y, Z = xyz_camera[:, 0], xyz_camera[:, 1], xyz_camera[:, 2]
        safe_Z = Z.clamp_min(1e-6)

        tan_fovx = math.tan(camera._FoVx * 0.5)
        tan_fovy = math.tan(camera._FoVy * 0.5)
        limx = 1.3 * tan_fovx
        limy = 1.3 * tan_fovy

        txtz = X / safe_Z
        tytz = Y / safe_Z
        Xc = torch.clamp(txtz, -limx, limx) * safe_Z
        Yc = torch.clamp(tytz, -limy, limy) * safe_Z

        xpix = fx * Xc / safe_Z + cx
        ypix = fy * Yc / safe_Z + cy
        means2D = torch.stack([xpix, ypix], dim=-1)

        cov3d = gaussians.get_covariance
        cov_cam = Rv.unsqueeze(0) @ cov3d @ Rv.t().unsqueeze(0)

        jacobian = torch.zeros((num_points, 2, 3), dtype=dtype, device=device)
        inv_z = 1.0 / safe_Z
        inv_z2 = inv_z.square()
        jacobian[:, 0, 0] = fx * inv_z
        jacobian[:, 0, 2] = -fx * Xc * inv_z2
        jacobian[:, 1, 1] = fy * inv_z
        jacobian[:, 1, 2] = -fy * Yc * inv_z2

        cov2d = jacobian @ cov_cam @ jacobian.transpose(-1, -2)
        cov2d[:, 0, 0] += 0.3
        cov2d[:, 1, 1] += 0.3
        cov2d = cov2d * float(scale_modifier)

        conics = torch.linalg.inv(cov2d)
        eigvals = torch.linalg.eigvalsh(cov2d).clamp_min(1e-8)
        radii = torch.ceil(3.0 * torch.sqrt(eigvals[:, 1]))
        radii = radii.clamp(self.radius_min, self.radius_max)

        return {
            "means2D": means2D,
            "cov2D": cov2d,
            "conics": conics,
            "depths": Z,
            "radii": radii,
        }

    def _frustum_culling(
        self,
        means2D: torch.Tensor,
        depths: torch.Tensor,
        radii: torch.Tensor,
        settings: RenderSettings,
    ) -> torch.Tensor:
        H, W = settings.image_height, settings.image_width
        x = means2D[:, 0]
        y = means2D[:, 1]
        return (
            torch.isfinite(means2D).all(dim=-1)
            & torch.isfinite(depths)
            & torch.isfinite(radii)
            & (depths > 0.0)
            & (x >= -radii)
            & (x < W + radii)
            & (y >= -radii)
            & (y < H + radii)
            & (radii > 0.0)
        )

    def _sort_gaussians_by_depth(self, visibility_filter: torch.Tensor, depths: torch.Tensor) -> torch.Tensor:
        indices = torch.nonzero(visibility_filter, as_tuple=False).flatten()
        return indices[torch.argsort(depths[indices])]

    def _build_tile_bins(
        self,
        sorted_indices: torch.Tensor,
        means2D: torch.Tensor,
        depths: torch.Tensor,
        radii: torch.Tensor,
        image_height: int,
        image_width: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tile_size = self.tile_size
        tiles_x = math.ceil(image_width / tile_size)
        tiles_y = math.ceil(image_height / tile_size)
        num_tiles = tiles_x * tiles_y

        if sorted_indices.numel() == 0:
            return (
                torch.zeros(num_tiles + 1, dtype=torch.int32, device=device),
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.int32, device=device),
            )

        ids = sorted_indices.detach()
        means = means2D[ids].detach()
        gaussian_radii = radii[ids].detach()
        gaussian_depths = depths[ids].detach().to(torch.float32)

        x0 = torch.clamp(torch.floor(means[:, 0] - gaussian_radii).to(torch.int32), min=0, max=image_width)
        x1 = torch.clamp(torch.ceil(means[:, 0] + gaussian_radii + 1).to(torch.int32), min=0, max=image_width)
        y0 = torch.clamp(torch.floor(means[:, 1] - gaussian_radii).to(torch.int32), min=0, max=image_height)
        y1 = torch.clamp(torch.ceil(means[:, 1] + gaussian_radii + 1).to(torch.int32), min=0, max=image_height)

        valid = (x0 < x1) & (y0 < y1)
        if not torch.any(valid):
            return (
                torch.zeros(num_tiles + 1, dtype=torch.int32, device=device),
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.int32, device=device),
            )

        ids = ids[valid]
        x0 = x0[valid]
        x1 = x1[valid]
        y0 = y0[valid]
        y1 = y1[valid]
        gaussian_depths = gaussian_depths[valid]

        tx0 = torch.div(x0, tile_size, rounding_mode="floor")
        tx1 = torch.div(x1 - 1, tile_size, rounding_mode="floor")
        ty0 = torch.div(y0, tile_size, rounding_mode="floor")
        ty1 = torch.div(y1 - 1, tile_size, rounding_mode="floor")

        count_x = tx1 - tx0 + 1
        count_y = ty1 - ty0 + 1
        tiles_touched = count_x * count_y

        if tiles_touched.numel() == 0 or int(tiles_touched.sum().item()) == 0:
            return (
                torch.zeros(num_tiles + 1, dtype=torch.int32, device=device),
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.int32, device=device),
            )

        offsets = torch.cumsum(tiles_touched, dim=0, dtype=torch.int64)
        starts = offsets - tiles_touched.to(torch.int64)
        total_instances = int(offsets[-1].item())
        expanded_ids = ids.repeat_interleave(tiles_touched)

        repeated_starts = starts.repeat_interleave(tiles_touched)
        local_index = torch.arange(total_instances, device=device, dtype=torch.int64) - repeated_starts

        expanded_count_x = count_x.to(torch.int64).repeat_interleave(tiles_touched)
        expanded_tx0 = tx0.to(torch.int64).repeat_interleave(tiles_touched)
        expanded_ty0 = ty0.to(torch.int64).repeat_interleave(tiles_touched)

        tile_x = expanded_tx0 + torch.remainder(local_index, expanded_count_x)
        tile_y = expanded_ty0 + torch.div(local_index, expanded_count_x, rounding_mode="floor")
        tile_id = (tile_y * tiles_x + tile_x).to(torch.int64)

        expanded_depths = gaussian_depths.repeat_interleave(tiles_touched).contiguous()
        depth_bits = expanded_depths.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        sort_keys = (tile_id << 32) | depth_bits

        order = torch.argsort(sort_keys)
        sorted_tile_id = tile_id[order]
        point_list = expanded_ids[order]

        counts = torch.bincount(sorted_tile_id.to(torch.long), minlength=num_tiles)
        tile_offsets = torch.zeros(num_tiles + 1, dtype=torch.int32, device=device)
        tile_offsets[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
        return tile_offsets, point_list, tiles_touched.to(torch.int32)

    def _tile_rasterization(
        self,
        tile_ranges: torch.Tensor,
        point_list: torch.Tensor,
        means2D: torch.Tensor,
        conic_opacity: torch.Tensor,
        depths: torch.Tensor,
        colors: torch.Tensor,
        bg: torch.Tensor,
        settings: RenderSettings,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        backend = settings.raster_backend if settings.raster_backend != "auto" else self.raster_backend
        if backend == "auto":
            backend = "triton" if (TRITON_AVAILABLE and means2D.is_cuda) else "torch"

        if backend == "triton" and TRITON_AVAILABLE and means2D.is_cuda:
            return _TritonRasterizeFunction.apply(
                means2D,
                conic_opacity,
                depths,
                colors,
                point_list,
                tile_ranges,
                bg,
                settings.image_height,
                settings.image_width,
                self.tile_size,
            )

        return _rasterize_tiles_torch(
            tile_ranges,
            point_list,
            means2D,
            conic_opacity,
            depths,
            colors,
            bg,
            settings.image_height,
            settings.image_width,
            self.tile_size,
        )

    def _get_world_view_transform(
        self,
        camera: Camera,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        value = getattr(camera, "world_view_transform")
        world_view = value() if callable(value) else value
        return world_view.to(device=device, dtype=dtype)
