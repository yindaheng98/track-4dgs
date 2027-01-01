"""Weighted linear least-squares triangulation from multi-view pixels."""

from collections.abc import Sequence
from typing import Tuple

import torch
from gaussian_splatting import Camera

from .dlt import build_dlt_equations
from .grad import ClampGradient
from .triangulate import build_projection_matrix


def triangulate_ls(
    coords: torch.Tensor,
    weights: torch.Tensor,
    cameras: Sequence[Camera],
    equation_clamp_gradient_min: float | None = None,
    equation_clamp_gradient_max: float | None = None,
    weight_clamp_gradient_min: float | None = None,
    weight_clamp_gradient_max: float | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triangulate finite 3D points with weighted linear least squares.

    For each point, the homogeneous projection equations are partitioned as
    ``A = [B c]`` and solved with the finite-point constraint ``W = 1``:

    ``argmin_X ||B X + c||_2^2``.

    Each camera's two equations are multiplied by its observation weight.
    This is the inhomogeneous (Linear-LS) method, not homogeneous DLT.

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
        errors: ``(V, S, 2)`` — weighted algebraic residual ``B X + c``
            for every equation and valid point, one ``(x, y)`` pair per camera.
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
    if S == 0:
        valid = torch.zeros(K, dtype=torch.bool, device=coords.device)
        return (
            coords.new_empty((0, 3)),
            coords.new_empty((0, 0, 2)),
            valid,
        )

    equations = []

    for s, camera in enumerate(cameras):
        W_img = camera.image_width
        H_img = camera.image_height

        P = build_projection_matrix(camera, (H_img, W_img))
        A = build_dlt_equations(coords[:, s, :], P)
        equations.append(A)

    # Linear LS also becomes arbitrarily sensitive as the ray system loses
    # rank.  Keep its forward solution exact while containing only gradients
    # returned through the solver branch.
    solver_A = ClampGradient.apply(
        torch.stack(equations, dim=1),
        equation_clamp_gradient_min,
        equation_clamp_gradient_max,
    )
    solver_weights = ClampGradient.apply(
        weights,
        weight_clamp_gradient_min,
        weight_clamp_gradient_max,
    )
    active = weights > 0
    weighted_A = solver_A * solver_weights[..., None, None]
    A = torch.where(
        active[..., None, None], weighted_A, torch.zeros_like(weighted_A),
    ).reshape(K, 2 * S, 4)
    B = A[..., :3]
    c = A[..., 3:4]

    # As in the previous DLT implementation, require observations from at
    # least two cameras. Zero-weight rows remain in the batched systems but
    # make no contribution to the least-squares objective.
    valid = (weights > 0).sum(dim=1) >= 2
    if not torch.any(valid):
        return (
            B.new_empty((0, 3)),
            B.new_empty((0, S, 2)),
            valid,
        )

    points = torch.linalg.lstsq(B[valid], -c[valid]).solution.squeeze(-1)
    errors = (B[valid] @ points.unsqueeze(-1) + c[valid]).squeeze(-1).reshape(-1, S, 2)

    finite = torch.isfinite(points).all(dim=-1) & torch.isfinite(errors).flatten(1).all(dim=-1)
    if not torch.all(finite):
        valid_indices = valid.nonzero(as_tuple=False).squeeze(-1)
        valid[valid_indices[~finite]] = False
        points = points[finite]
        errors = errors[finite]

    return points, errors, valid
