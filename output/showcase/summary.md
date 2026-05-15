# Showcase Summary

- image size: `256x256`
- gaussians: `512`
- benchmark iterations: `20`
- torch: `164.430 ms`
- triton: `4.562 ms`
- speedup: `36.04x`

## Assets

- torch render: `results/showcase/render_torch.png`
- triton render: `results/showcase/render_triton.png`
- hero render: `results/showcase/hero_triton.png`

## Narrative

This project packages a minimal 3D Gaussian Splatting renderer around a Triton port of the
tile-based diff-gaussian-rasterization forward pipeline. The showcase highlights both the
visual output and the renderer speedup over the pure PyTorch baseline.