"""Differentiable DLT refit after detached RANSAC selection."""

from typing import Literal, Sequence, Tuple

import torch
from gaussian_splatting import Camera

from .parallax import observation_pair_parallax_mask
from .ransac import select_triangulation_inliers
from .triangulate import build_projection_matrix, triangulate


def triangulate_ransac(
    coords: torch.Tensor,
    weights: torch.Tensor,
    cameras: Sequence[Camera],
    n_hypotheses: int = 10,
    reprojection_error_threshold: float = 15.0,
    min_inliers: int = 2,
    min_parallax_degrees: float = 1.0,
    selection_chunk_size: int = 4096,
    pair_selection_strategy: Literal["weight", "random"] = "weight",
    equation_clamp_gradient_min: float | None = None,
    equation_clamp_gradient_max: float | None = None,
    weight_clamp_gradient_min: float | None = None,
    weight_clamp_gradient_max: float | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triangulate after detached RANSAC inlier selection.

    RANSAC hypotheses and their discrete consensus selection are intentionally
    detached. The final DLT refit gives selected inlier views equal weight, so
    gradients reach their coordinates while excluded views receive zero
    gradient through this geometry branch.

    Args:
        coords: ``(K, S, 2)`` pixel coordinates in ``(x, y)`` order.
        weights: ``(K, S)`` non-negative observation weights.
        cameras: the *S* corresponding cameras.
        n_hypotheses: number of two-view hypotheses evaluated per point.
        reprojection_error_threshold: pixel L2 threshold for consensus.
        min_inliers: minimum accepted consensus size.
        min_parallax_degrees: minimum angle between any two winning inlier
            rays. Zero disables parallax filtering.
        pair_selection_strategy: select view pairs by joint weight or uniformly
            at random without replacement.
        selection_chunk_size: maximum number of points whose RANSAC
            hypotheses are materialized together. This bounds the temporary
            ``O(K * n_hypotheses * S)`` selection memory.
        equation_clamp_gradient_min: minimum final-refit equation gradient.
        equation_clamp_gradient_max: maximum final-refit equation gradient.
        weight_clamp_gradient_min: minimum final-refit weight gradient.
        weight_clamp_gradient_max: maximum final-refit weight gradient.

    Returns:
        points: ``(V, 3)`` final differentiable inlier-only DLT estimates.
        residual: ``(V, S, 2)`` weighted algebraic residuals, with zero
            ``(x, y)`` pairs for excluded views.
        valid: ``(K,)`` final DLT validity mask.
    """
    assert coords.ndim == 3 and coords.shape[-1] == 2
    assert weights.shape == coords.shape[:2]
    assert len(cameras) == coords.shape[1] and len(cameras) >= 2
    assert selection_chunk_size >= 1
    assert min_parallax_degrees >= 0.0

    projection_matrices = torch.stack([
        build_projection_matrix(
            camera,
            (camera.image_height, camera.image_width),
        ) for camera in cameras], dim=0)
    valid = (weights > 0.0).sum(dim=-1) >= 2
    valid_coords = coords[valid]
    valid_weights = weights[valid]
    inlier_chunks = []
    for start in range(0, valid_coords.shape[0], selection_chunk_size):
        end = min(start + selection_chunk_size, valid_coords.shape[0])
        inliers = select_triangulation_inliers(
            valid_coords[start:end].detach(),
            valid_weights[start:end].detach(),
            projection_matrices,
            n_hypotheses=n_hypotheses,
            reprojection_error_threshold=reprojection_error_threshold,
            min_inliers=min_inliers,
            pair_selection_strategy=pair_selection_strategy,
        )
        if min_parallax_degrees:
            pair_mask = observation_pair_parallax_mask(
                valid_coords[start:end].detach(),
                cameras,
                min_parallax_degrees,
                inliers,
            )
            inliers &= pair_mask.any(dim=-1, keepdim=True)
        inlier_chunks.append(inliers)
    inliers = torch.zeros_like(weights, dtype=torch.bool)
    if inlier_chunks:
        inliers[valid] = torch.cat(inlier_chunks, dim=0)
    safe_coords = torch.where(inliers[..., None], coords, torch.zeros_like(coords))
    inlier_weights = inliers.to(weights.dtype)
    return triangulate(
        safe_coords,
        inlier_weights,
        cameras,
        equation_clamp_gradient_min=equation_clamp_gradient_min,
        equation_clamp_gradient_max=equation_clamp_gradient_max,
        weight_clamp_gradient_min=weight_clamp_gradient_min,
        weight_clamp_gradient_max=weight_clamp_gradient_max,
    )
