"""Batched weighted DLT triangulation."""

from typing import Tuple

import torch


def build_dlt_equations(
    coords: torch.Tensor,
    projection_matrices: torch.Tensor,
) -> torch.Tensor:
    """Build two homogeneous DLT equations per pixel observation.

    Leading dimensions of ``coords`` and ``projection_matrices`` follow
    standard broadcasting rules.

    Args:
        coords: ``(..., 2)`` pixel coordinates in ``(x, y)`` order.
        projection_matrices: broadcastable ``(..., 3, 4)`` camera projection
            matrices.

    Returns:
        ``(..., 2, 4)`` DLT equations.
    """
    p0 = projection_matrices[..., 0, :]
    p1 = projection_matrices[..., 1, :]
    p2 = projection_matrices[..., 2, :]
    return torch.stack([
        coords[..., 0, None] * p2 - p0,
        coords[..., 1, None] * p2 - p1,
    ], dim=-2)


def weighted_dlt(
    equations: torch.Tensor,
    weights: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve batched weighted DLT equations.

    Args:
        equations: ``(B, S, 2, 4)`` DLT equations.
        weights: ``(B, S)`` per-observation weights.
        eps: positive numerical floor for homogeneous division.

    Returns:
        points: ``(B, 3)`` triangulated 3D points.
        errors: ``(B, S, 2)`` weighted algebraic residuals, one ``(x, y)``
            pair per camera.
        valid: ``(B,)`` mask for finite solutions with valid homogeneous scale.
    """
    assert equations.ndim == 4 and equations.shape[-2:] == (2, 4)
    assert weights.shape == equations.shape[:2]
    B, S = weights.shape
    assert eps > 0

    equation_matrix = (equations * weights[..., None, None]).reshape(B, 2 * S, 4)

    _, _, vh = torch.linalg.svd(equation_matrix, full_matrices=False)
    p_hom = vh[:, -1]
    denominator = p_hom[:, 3:4]
    normalized_hom = p_hom / denominator
    points = normalized_hom[:, :3]
    errors = torch.einsum("bi,bji->bj", normalized_hom, equation_matrix).reshape(B, S, 2)
    valid = (
        (denominator[:, 0].abs() > eps)
        & torch.isfinite(points).all(dim=-1)
        & torch.isfinite(errors).flatten(1).all(dim=-1)
    )
    points = torch.where(valid[:, None], points, torch.zeros_like(points))
    errors = torch.where(valid[:, None, None], errors, torch.zeros_like(errors))
    return points, errors, valid
