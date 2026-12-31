"""The sampled Blender views at one timestep.

Each frame is a :class:`~gaussian_splatting.dataset.CameraDataset`.
``len`` counts cameras. :meth:`BlenderFrame.__getitem__` inverts that view's
OpenCV camera-to-world pose and builds the camera with the rendered still.
"""

from collections.abc import Sequence

import torch
from gaussian_splatting.camera import Camera, build_camera
from gaussian_splatting.dataset import CameraDataset
from gaussian_splatting.utils import focal2fov


class BlenderFrame(CameraDataset):
    """The sampled views at one Blender timestep.

    ``images`` is one ``(3, H, W)`` float32 RGB still per camera, in ``[0, 1]``.
    ``c2ws`` is ``(V, 4, 4)`` OpenCV camera-to-world. Every frame of one sample
    shares the same poses. ``height``, ``width``, and ``focal`` are the pinhole
    used to render those stills. ``focal`` is in pixels, with ``fx = fy`` and
    the principal point at the image center.
    """

    def __init__(
            self,
            images: Sequence[torch.Tensor],
            c2ws: torch.Tensor,
            height: int,
            width: int,
            focal: float,
            device: str = "cpu"):
        if c2ws.ndim != 3 or tuple(c2ws.shape[-2:]) != (4, 4):
            raise ValueError("c2ws must have shape [V, 4, 4]")
        if len(images) != int(c2ws.shape[0]):
            raise ValueError("images must have one still per camera")
        if height <= 0 or width <= 0 or focal <= 0:
            raise ValueError("height, width, and focal must be positive")
        self.images = list(images)
        self.c2ws = c2ws
        self.height = height
        self.width = width
        self.focal = focal
        self.device = device

    def to(self, device) -> "BlenderFrame":
        """Move the stills and poses onto ``device``."""

        self.images = [image.to(device) for image in self.images]
        self.c2ws = self.c2ws.to(device)
        self.device = device
        return self

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Camera:
        """Invert ``c2ws[idx]`` to world-to-camera and attach ``images[idx]``."""

        image = self.images[idx]
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(f"image {idx} is {tuple(image.shape)}, expected (3, H, W)")
        w2c = torch.linalg.inv(self.c2ws[idx].detach().to(dtype=torch.float32))
        camera = build_camera(
            image_height=self.height,
            image_width=self.width,
            FoVx=focal2fov(self.focal, self.width),
            FoVy=focal2fov(self.focal, self.height),
            R=w2c[:3, :3].contiguous(),
            T=w2c[:3, 3].contiguous(),
            device=self.device,
        )
        return camera._replace(
            ground_truth_image=image.to(device=self.device, dtype=torch.float32),
        )
