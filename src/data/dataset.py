from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.core.camera import Camera


class CameraDataset:
    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self.cameras: List[Camera] = []
        self.train_cameras: List[Camera] = []
        self.test_cameras: List[Camera] = []

    def load_cameras(self) -> None:
        raise NotImplementedError("CameraDataset.load_cameras must be implemented by a concrete dataset.")

    def split_train_test(self, split_ratio: float = 0.9) -> None:
        if not self.cameras:
            self.train_cameras = []
            self.test_cameras = []
            return

        cameras = list(self.cameras)
        random.shuffle(cameras)
        split = max(1, int(len(cameras) * split_ratio))
        self.train_cameras = cameras[:split]
        self.test_cameras = cameras[split:]

    def get_train_cameras(self) -> List[Camera]:
        return self.train_cameras

    def get_test_cameras(self) -> List[Camera]:
        return self.test_cameras

    def get_scene_info(self) -> Dict[str, Any]:
        return {
            "num_cameras": len(self.cameras),
            "data_path": str(self.data_path),
        }


class COLMAPDataset(CameraDataset):
    """Placeholder COLMAP dataset wrapper for the demo project."""

    def load_cameras(self) -> None:
        raise NotImplementedError("COLMAP loading is not implemented in this minimal demo yet.")

    def _read_cameras_txt(self) -> Dict[str, Any]:
        raise NotImplementedError

    def _read_images_txt(self) -> Dict[str, Any]:
        raise NotImplementedError

    def _read_points3d_txt(self) -> np.ndarray:
        raise NotImplementedError

    def get_point_cloud_path(self) -> str:
        txt_path = self.data_path / "points3D.txt"
        if txt_path.exists():
            return str(txt_path)
        npz_path = self.data_path / "points3D.npz"
        return str(npz_path)
