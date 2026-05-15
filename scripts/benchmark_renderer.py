from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.config import TrainingConfig
from main import benchmark_renderer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark mini-3dgs renderer backends.")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-points", type=int, default=512)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        image_height=args.image_size,
        image_width=args.image_size,
        device=args.device,
    )

    for backend in ("torch", "triton"):
        avg_ms = benchmark_renderer(config, backend=backend, num_points=args.num_points, iterations=args.iters)
        print(f"{backend:>6}: {avg_ms:.3f} ms")


if __name__ == "__main__":
    main()
