from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None


@dataclass
class TrainingConfig:
    """Project-wide configuration for training and demo rendering."""

    data_path: str = "data/scene"
    output_path: str = "output"

    iterations: int = 2000
    learning_rate: float = 0.0025
    batch_size: int = 1

    position_lr_init: float = 0.00016
    position_lr_final: float = 0.0000016
    position_lr_delay_mult: float = 0.01
    position_lr_max_steps: int = 30000

    feature_lr: float = 0.0025
    opacity_lr: float = 0.05
    scaling_lr: float = 0.005
    rotation_lr: float = 0.001

    densify_from_iter: int = 500
    densify_until_iter: int = 1500
    densify_grad_threshold: float = 0.0002
    densify_interval: int = 100

    image_height: int = 512
    image_width: int = 512
    tile_size: int = 16
    renderer_backend: str = "auto"

    device: str = "cuda"


class ConfigManager:
    """YAML-backed config loader/saver."""

    @staticmethod
    def load_from_yaml(config_path: str) -> TrainingConfig:
        if yaml is None:
            raise ImportError("PyYAML is not installed. Run `pip install pyyaml`.")

        with open(config_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return TrainingConfig(**data)

    @staticmethod
    def save_to_yaml(config: TrainingConfig, config_path: str) -> None:
        if yaml is None:
            raise ImportError("PyYAML is not installed. Run `pip install pyyaml`.")

        Path(config_path).parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(asdict(config), handle, allow_unicode=True, sort_keys=False)

    @staticmethod
    def get_default_config() -> TrainingConfig:
        return TrainingConfig()
