from __future__ import annotations

from config.config import TrainingConfig
from main import render_demo


if __name__ == "__main__":
    config = TrainingConfig(image_height=512, image_width=512)
    path = render_demo(config, backend="auto", output_path="output/examples/simple_scene.png", num_points=384)
    print(f"rendered example to {path}")
