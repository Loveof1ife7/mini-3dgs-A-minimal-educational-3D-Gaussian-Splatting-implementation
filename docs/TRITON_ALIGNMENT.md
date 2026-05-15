# Triton Alignment Notes

This project keeps `dependency/diff-gaussian-rasterization` in-tree as the reference target.

The current `src/core/renderer.py` mirrors the reference forward pipeline in four explicit stages:

1. `preprocess`
   - project 3D means into screen space
   - build screen-space covariance
   - invert covariance into packed conic form
   - estimate pixel radius / touched tiles

2. `duplicateWithKeys` style expansion
   - expand each visible Gaussian to all overlapped tiles
   - pack tile/depth ordering keys

3. `sort + range build`
   - sort expanded entries by tile id and depth
   - build a compact `tile_ranges` buffer analogous to the reference `ranges`

4. `per-tile render`
   - launch one Triton program per tile
   - consume `point_list` and `tile_ranges`
   - accumulate RGB, alpha, depth, `final_T`, and `n_contrib`

## What is already aligned

- Tile-based front-to-back compositing
- Packed `conic_opacity`
- Range-based per-tile workloads
- `point_list` sorted by tile and depth
- `final_T` and `n_contrib` outputs for analysis/debugging

## What is still simplified

- SH shading is not yet ported
- Backward is not fused Triton; it replays the equivalent torch graph
- Tile expansion and sorting are vectorized torch operations, not dedicated Triton kernels
- The current kernel is tuned for readability and demo value over absolute peak throughput

## Why this is still useful

For a portfolio / representative project, this split is a good trade-off:

- the renderer is genuinely Triton-accelerated in the render stage
- the pipeline structure remains close to the official CUDA implementation
- the code stays readable enough to explain in interviews, blog posts, or project pages
