"""One camera view across frames, and the images of that camera sequence."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from gaussian_splatting.camera import Camera
from gaussian_splatting.dataset import CameraDataset


@dataclass
class ViewCameraDataset(CameraDataset, Sequence[Camera]):
    """Read one view across frames, leaving caching to each frame's dataset."""

    cameras_list: list[CameraDataset]
    view: int

    def to(self, device: torch.device | str) -> "ViewCameraDataset":
        self.cameras_list = [dataset.to(device) for dataset in self.cameras_list]
        return self

    def __len__(self) -> int:
        return len(self.cameras_list)

    def __getitem__(self, index: int) -> Camera:
        return self.cameras_list[index][self.view]


@dataclass(frozen=True)
class ViewImageDataset(Sequence[torch.Tensor]):
    cameras: CameraDataset

    def __len__(self) -> int:
        return len(self.cameras)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.cameras[index].ground_truth_image
