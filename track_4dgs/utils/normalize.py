"""Coordinate normalization helpers."""

from typing import Sequence

import torch
from gaussian_splatting import Camera
from gaussian_splatting.utils import fov2focal


def normalized_camera_points(
    uv: torch.Tensor,
    cameras: Sequence[Camera],
) -> torch.Tensor:
    """Convert pixel coordinates to homogeneous normalized-camera points."""
    intrinsics = uv.new_tensor([[
        fov2focal(camera.FoVx, camera.image_width),
        fov2focal(camera.FoVy, camera.image_height),
        camera.K[0, 2] - 0.5,
        camera.K[1, 2] - 0.5,
    ] for camera in cameras])
    return torch.cat([
        (uv - intrinsics[:, 2:]) / intrinsics[:, :2],
        torch.ones_like(uv[..., :1]),
    ], dim=-1)
