"""Parallax utilities for multi-view observations."""

from typing import Sequence

import torch
import torch.nn.functional as F
from gaussian_splatting import Camera

from .normalize import normalized_camera_points


def pair_parallax(
    directions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return view-pair indices and squared parallax sine for world-space rays.

    Args:
        directions: ``(K, S, 3)`` normalized world-space ray directions.

    Returns:
        source_idx: ``(P,)`` source-view indices.
        target_idx: ``(P,)`` target-view indices.
        parallax_sin_squared: ``(K, P)`` squared sine of each ray-pair angle.

    ``K`` is the point count, ``S`` the view count, and ``P = S * (S - 1) / 2`` the unordered view-pair count.
    """
    source_idx, target_idx = torch.triu_indices(
        directions.shape[1],
        directions.shape[1],
        offset=1,
        device=directions.device,
    )
    cosine = (directions[:, source_idx] * directions[:, target_idx]).sum(dim=-1)
    return source_idx, target_idx, (1.0 - cosine.square()).clamp_min(0.0)


@torch.no_grad()
def observation_pair_parallax_mask(
    coords: torch.Tensor,
    cameras: Sequence[Camera],
    min_parallax_degrees: float,
    observation_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the ``(K, P)`` mask of observation pairs with sufficient parallax.

    Pixel observations are converted to world-space rays. A pair is kept when
    ``sin(angle)^2`` of those rays strictly exceeds ``min_parallax_degrees``.

    Args:
        coords: ``(K, S, 2)`` pixel coordinates in ``(x, y)`` order.
        cameras: the *S* corresponding cameras.
        min_parallax_degrees: minimum informative viewing-line angle.
        observation_mask: optional ``(K, S)`` mask selecting observations to consider.
            ``None`` selects every observation.

    Returns:
        ``(K, P)`` mask in upper-triangle camera-pair order.

    ``K`` is the point count, ``S`` the camera count, and ``P = S * (S - 1) / 2``.
    """
    camera_directions = normalized_camera_points(coords, cameras)
    rotations = torch.stack([camera.R for camera in cameras])
    ray_directions = F.normalize(torch.einsum("ksc,scd->ksd", camera_directions, rotations), dim=-1)
    source_idx, target_idx, parallax_sin_squared = pair_parallax(ray_directions)
    if observation_mask is None:
        selected_pairs = torch.ones_like(parallax_sin_squared, dtype=torch.bool)
    else:
        selected_pairs = observation_mask[:, source_idx] & observation_mask[:, target_idx]
    min_parallax_sin_squared = torch.sin(ray_directions.new_tensor(min_parallax_degrees).deg2rad()).square()
    return selected_pairs & (parallax_sin_squared > min_parallax_sin_squared)
