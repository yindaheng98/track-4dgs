"""3D-to-2D projection utilities."""

from collections.abc import Sequence
from typing import Tuple

import torch
from gaussian_splatting import Camera
from gaussian_splatting.dataset import CameraDataset


def project_uvz(
    xyz: torch.Tensor,
    full_proj_transform: torch.Tensor,
    image_width: int,
    image_height: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project ``(K, 3)`` world points with a world-to-clip matrix.

    ``full_proj_transform`` is the 4x4 matrix stored on a camera.
    Returns ``(uv, z)``. ``z`` is camera-space depth and is positive in front of the camera.
    """

    p_hom = torch.cat([xyz, xyz.new_ones((xyz.shape[0], 1))], dim=1)
    p_hom = p_hom @ full_proj_transform
    p_w = 1.0 / (p_hom[:, -1:] + 1e-7)
    p_proj = p_hom[:, :-1] * p_w
    wh = xyz.new_tensor([[image_width, image_height]])
    uv = (p_proj[:, :2] + 1.0) * wh * 0.5 - 0.5
    return uv, p_hom[:, -1]


def project_in_frustum(
    xyz: torch.Tensor,
    full_proj_transform: torch.Tensor,
    image_width: int,
    image_height: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project ``(K, 3)`` world points and test the image frustum.

    Returns ``(uv, in_frustum)``. ``in_frustum`` is true when the point is in
    front of the camera and the pixel lies inside the image.
    """

    uv, z = project_uvz(xyz, full_proj_transform, image_width, image_height)
    in_frustum = (
        (z > 0)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] <= image_width - 1)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] <= image_height - 1)
    )
    return uv, in_frustum


def project_in_front(
    xyz: torch.Tensor,
    full_proj_transform: torch.Tensor,
    image_width: int,
    image_height: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project ``(K, 3)`` world points and test which lie in front of the camera.

    Returns ``(uv, in_front)``. ``in_front`` is true when camera-space depth is positive.
    A pixel outside the image stays true.
    """

    uv, z = project_uvz(xyz, full_proj_transform, image_width, image_height)
    return uv, z > 0


def full_proj_transform(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    image_width: int,
    image_height: int,
    R: torch.Tensor,
    T: torch.Tensor,
) -> torch.Tensor:
    """World-to-clip matrix for a pinhole camera, in the same layout as a camera's.

    ``R`` and ``T`` are world-to-camera. The near and far planes are ``0.01`` and
    ``100``. Points are row vectors, so the returned matrix is applied on the right.
    """

    R = R.to(dtype=torch.float32)
    T = T.to(device=R.device, dtype=torch.float32)
    znear = 0.01
    zfar = 100.0
    world_view = torch.eye(4, device=R.device, dtype=torch.float32)
    world_view[:3, :3] = R
    world_view[:3, 3] = T
    projection = torch.zeros((4, 4), device=R.device, dtype=torch.float32)
    projection[0, 0] = 2.0 * fx / image_width
    projection[1, 1] = 2.0 * fy / image_height
    projection[0, 2] = 2.0 * cx / image_width - 1.0
    projection[1, 2] = 2.0 * cy / image_height - 1.0
    projection[2, 2] = zfar / (zfar - znear)
    projection[2, 3] = -(zfar * znear) / (zfar - znear)
    projection[3, 2] = 1.0
    return world_view.T @ projection.T


def project_points(
    xyz: torch.Tensor,
    camera: Camera,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project 3D world points into one camera.

    ``xyz`` is ``(K, 3)`` in the camera's world. The camera supplies
    ``full_proj_transform``, ``image_width``, and ``image_height``.
    The return matches :func:`project_in_frustum`.
    """

    return project_in_frustum(xyz, camera.full_proj_transform, camera.image_width, camera.image_height)


def project_points_in_front(
    xyz: torch.Tensor,
    camera: Camera,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project 3D world points into one camera and test which lie in front of it.

    The return matches :func:`project_in_front`.
    """

    return project_in_front(xyz, camera.full_proj_transform, camera.image_width, camera.image_height)


def project_frames(
    worlds: torch.Tensor,
    frames: Sequence[CameraDataset],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project posed world points into every camera of ``frames``.

    ``worlds`` is ``(F, N, 3)`` and ``frames`` is one camera dataset per frame.
    Every dataset has the same cameras in the same order.
    Returns ``points`` ``(V, F, N, 2)`` pixels and ``in_frustum`` ``(V, F, N)`` bool.
    ``in_frustum`` is whether each point is in front of that camera and inside the image.
    """

    n_frames, n_points = len(frames), worlds.shape[1]
    n_views = len(frames[0])
    points = worlds.new_zeros((n_views, n_frames, n_points, 2))
    in_frustum = torch.zeros((n_views, n_frames, n_points), dtype=torch.bool, device=worlds.device)
    for frame_index, dataset in enumerate(frames):
        for view_index in range(n_views):
            uv, view_in_frustum = project_points(worlds[frame_index], dataset[view_index])
            points[view_index, frame_index] = uv
            in_frustum[view_index, frame_index] = view_in_frustum
    return points, in_frustum
