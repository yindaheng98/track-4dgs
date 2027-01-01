"""Weighted DLT triangulation from multi-view pixel 2D coords."""

from collections.abc import Sequence
from typing import Tuple

import torch
from gaussian_splatting import Camera
from gaussian_splatting.utils import fov2focal

from .dlt import build_dlt_equations, weighted_dlt
from .grad import ClampGradient


def build_projection_matrix(
    camera: Camera,
    image_size: Tuple[int, int],
) -> torch.Tensor:
    """Build the pixel-space camera projection matrix ``K [R | T]``.

    Args:
        camera: source camera.
        image_size: ``(H, W)`` of the pixel coordinate system.
    Returns:
        ``(3, 4)`` projection matrix mapping homogeneous world points to
        homogeneous pixel coordinates.
    """
    H, W = image_size
    fx = fov2focal(camera.FoVx, W)
    fy = fov2focal(camera.FoVy, H)
    cx = camera.K[0, 2] * W / camera.image_width - 0.5
    cy = camera.K[1, 2] * H / camera.image_height - 0.5
    K_mat = camera.R.new_tensor([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ])
    P = K_mat @ torch.cat([camera.R, camera.T.unsqueeze(-1)], dim=-1)
    return P


def triangulate(
    coords: torch.Tensor,
    weights: torch.Tensor,
    cameras: Sequence[Camera],
    equation_clamp_gradient_min: float | None = None,
    equation_clamp_gradient_max: float | None = None,
    weight_clamp_gradient_min: float | None = None,
    weight_clamp_gradient_max: float | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weighted DLT triangulation from pixel 2D coords.

    Args:
        coords: ``(K, S, 2)`` — ``(x, y)`` pixel coordinates.
        weights: ``(K, S)`` — per-observation weight.
        cameras: list of *S* cameras.
        equation_clamp_gradient_min: minimum equation gradient.
        equation_clamp_gradient_max: maximum equation gradient.
        weight_clamp_gradient_min: minimum weight gradient.
        weight_clamp_gradient_max: maximum weight gradient.

    Returns:
        points: ``(V, 3)`` — triangulated 3D positions for the *V*
            valid points only (``V = valid_mask.sum()``).
        errors: ``(V, S, 2)`` — per-valid-point weighted algebraic
            residual from the DLT system, one ``(x, y)`` pair per camera.
        valid_mask: ``(K,)`` — boolean mask indicating which of
            the *K* input points were successfully triangulated.
    """
    assert coords.ndim == 3 and coords.shape[2] == 2, (
        f"coords must be (K, S, 2), got {coords.shape}"
    )
    assert weights.ndim == 2 and weights.shape == coords.shape[:2], (
        f"weights must be (K, S) matching coords, got {weights.shape}"
    )
    K, S, _ = coords.shape
    assert len(cameras) == S, (
        f"expected {S} cameras matching coords dim 1, got {len(cameras)}"
    )

    equations: list[torch.Tensor] = []
    for s, camera in enumerate(cameras):
        W_img = camera.image_width
        H_img = camera.image_height

        P = build_projection_matrix(camera, (H_img, W_img))
        A = build_dlt_equations(coords[:, s, :], P)
        equations.append(A)

    equation_matrix = torch.stack(equations, dim=1)
    valid = (weights > 0).sum(dim=1) >= 2
    if not torch.any(valid):
        return (
            equation_matrix.new_empty((0, 3)),
            equation_matrix.new_empty((0, S, 2)),
            valid,
        )

    valid_indices = valid.nonzero(as_tuple=False).squeeze(-1)
    # DLT is smooth in ordinary configurations but its SVD and homogeneous
    # division have unbounded derivatives near degenerate rays.  Bound only
    # the gradient returned by the solver branch; forward geometry and direct
    # coordinate/weight supervision remain unchanged.
    solver_equations = ClampGradient.apply(
        equation_matrix[valid_indices],
        equation_clamp_gradient_min,
        equation_clamp_gradient_max,
    )
    solver_weights = ClampGradient.apply(
        weights[valid_indices],
        weight_clamp_gradient_min,
        weight_clamp_gradient_max,
    )
    points, errors, dlt_valid = weighted_dlt(
        solver_equations,
        solver_weights,
    )
    valid[valid_indices] = dlt_valid
    points = points[dlt_valid]
    errors = errors[dlt_valid]

    return points, errors, valid
