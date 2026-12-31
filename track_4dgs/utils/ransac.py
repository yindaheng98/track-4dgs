"""Pure tensor RANSAC selection for batched multi-view triangulation."""

from typing import Literal, Tuple

import torch

from .dlt import build_dlt_equations, weighted_dlt


def sample_view_pairs(
    weights: torch.Tensor,
    n_hypotheses: int,
    strategy: Literal["weight", "random"] = "weight",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select per-point view pairs using the requested strategy.

    Args:
        weights: ``(B, S)`` observation weights.
        n_hypotheses: maximum number of pairs selected per point.
        strategy: ``"weight"`` ranks pairs by their joint weight;
            ``"random"`` samples valid pairs uniformly without replacement.

    Returns:
        sampled_views: ``(B, H, 2)`` view indices.
        sampled_valid: ``(B, H)`` mask selecting available pairs.
        ``H = min(n_hypotheses, S * (S - 1) / 2)``.
    """
    assert weights.ndim == 2
    assert weights.shape[1] >= 2
    assert n_hypotheses >= 1
    assert strategy in ("weight", "random")

    n_views = weights.shape[1]
    # The possible index combinations are shared by the whole batch because
    # every point uses the same S camera slots: (P, 2), P = S * (S - 1) / 2.
    view_pairs = torch.combinations(torch.arange(n_views, device=weights.device), r=2)

    # Gather each point's two weights for every common pair: (B, P, 2).
    pair_weights = weights[:, view_pairs]

    # Score pairs independently for each point. Random scores produce uniform
    # sampling without replacement through top-k; weight scores favor two
    # jointly strong observations.
    if strategy == "weight":
        pair_scores = pair_weights.prod(dim=-1)
    else:
        pair_scores = torch.rand(
            pair_weights.shape[:2],
            dtype=weights.dtype,
            device=weights.device,
        )
    pair_scores = pair_scores.masked_fill(
        (pair_weights <= 0.0).any(dim=-1),
        float("-inf"),
    )

    # Select the H highest-scoring pair-table rows independently per batch.
    hypothesis_count = min(n_hypotheses, view_pairs.shape[0])
    selected_scores, selected_pair_indices = pair_scores.topk(
        hypothesis_count,
        dim=-1,
        largest=True,
        sorted=True,
    )

    # Keep unavailable top-k slots masked instead of filling them with repeated
    # pairs. Downstream geometry can then skip those slots entirely.
    selected_valid = selected_scores > float("-inf")

    # Convert pair-table row indices (B, H) to camera indices (B, H, 2).
    return view_pairs[selected_pair_indices], selected_valid


def triangulate_view_pairs(
    coords: torch.Tensor,
    weights: torch.Tensor,
    projection_matrices: torch.Tensor,
    sampled_views: torch.Tensor,
    sampled_valid: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Triangulate only available sampled view pairs.

    Args:
        coords: ``(B, S, 2)`` pixel coordinates.
        weights: ``(B, S)`` observation weights.
        projection_matrices: ``(S, 3, 4)`` camera projection matrices.
        sampled_views: ``(B, H, 2)`` selected view indices.
        sampled_valid: ``(B, H)`` mask selecting available pairs.
        eps: numerical floor used by weighted DLT.

    Returns:
        hypotheses: ``(B, H, 3)`` triangulated points. Unavailable pair slots
            remain zero.
        hypothesis_valid: ``(B, H)`` mask combining pair availability and DLT
            solution validity.
    """
    assert coords.ndim == 3 and coords.shape[-1] == 2
    assert weights.shape == coords.shape[:2]
    assert projection_matrices.shape == (coords.shape[1], 3, 4)
    assert sampled_views.ndim == 3 and sampled_views.shape[0] == coords.shape[0]
    assert sampled_views.shape[-1] == 2
    assert sampled_valid.shape == sampled_views.shape[:2]
    assert eps > 0.0

    batch_size, n_hypotheses, _ = sampled_views.shape

    # Allocate the fixed batched output layout expected by consensus
    # evaluation. Only compact valid-pair results will be scattered into it.
    hypotheses = coords.new_zeros((batch_size, n_hypotheses, 3))
    hypothesis_valid = torch.zeros_like(sampled_valid)

    # Flatten the ragged set of available pairs into N (batch, hypothesis)
    # locations, avoiding DLT work for unavailable padded slots.
    batch_indices, hypothesis_indices = sampled_valid.nonzero(as_tuple=True)
    if batch_indices.numel() == 0:
        return hypotheses, hypothesis_valid

    # Gather the two observations and camera matrices for each valid pair:
    # views (N, 2), coords (N, 2, 2), weights (N, 2), P (N, 2, 3, 4).
    valid_sampled_views = sampled_views[batch_indices, hypothesis_indices]
    sampled_coords = coords[batch_indices[:, None], valid_sampled_views]
    sampled_weights = weights[batch_indices[:, None], valid_sampled_views]
    sampled_projection_matrices = projection_matrices[valid_sampled_views]

    # Build two projection equations per view and solve N compact two-view
    # weighted-DLT systems.
    sampled_equations = build_dlt_equations(
        sampled_coords,
        sampled_projection_matrices,
    )
    valid_hypotheses, _, dlt_valid = weighted_dlt(
        sampled_equations,
        sampled_weights,
        eps=eps,
    )

    # Restore the compact results to their original (B, H) pair slots.
    hypotheses[batch_indices, hypothesis_indices] = valid_hypotheses
    hypothesis_valid[batch_indices, hypothesis_indices] = dlt_valid
    return hypotheses, hypothesis_valid


def evaluate_triangulation_consensus(
    hypotheses: torch.Tensor,
    hypothesis_valid: torch.Tensor,
    coords: torch.Tensor,
    weights: torch.Tensor,
    projection_matrices: torch.Tensor,
    reprojection_error_threshold: float,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reproject valid hypotheses and build per-view consensus masks.

    Args:
        hypotheses: ``(B, H, 3)`` triangulated candidate points.
        hypothesis_valid: ``(B, H)`` mask selecting valid candidates.
        coords: ``(B, S, 2)`` observed pixel coordinates.
        weights: ``(B, S)`` observation weights.
        projection_matrices: ``(S, 3, 4)`` camera projection matrices.
        reprojection_error_threshold: maximum pixel L2 error for an inlier.
        eps: numerical floor for homogeneous division.

    Returns:
        inliers: ``(B, H, S)`` per-candidate consensus masks.
        reprojection_error: ``(B, H, S)`` pixel reprojection errors.
    """
    assert coords.ndim == 3 and coords.shape[-1] == 2
    assert weights.shape == coords.shape[:2]
    assert projection_matrices.shape == (coords.shape[1], 3, 4)
    assert hypotheses.ndim == 3 and hypotheses.shape[-1] == 3
    assert hypothesis_valid.shape == hypotheses.shape[:2]
    assert reprojection_error_threshold > 0.0
    assert eps > 0.0

    batch_size, n_hypotheses = hypothesis_valid.shape
    n_views = coords.shape[1]

    # Allocate full batched outputs. Invalid hypothesis slots remain all-false
    # with infinite errors and therefore cannot win consensus selection.
    inliers = torch.zeros(
        (batch_size, n_hypotheses, n_views),
        dtype=torch.bool,
        device=coords.device,
    )
    reprojection_error = coords.new_full(
        (batch_size, n_hypotheses, n_views),
        float("inf"),
    )

    # Compact (B, H) to N valid candidates so projection work scales with the
    # number of successful DLT hypotheses instead of B * H.
    batch_indices, hypothesis_indices = hypothesis_valid.nonzero(as_tuple=True)
    if batch_indices.numel() == 0:
        return inliers, reprojection_error

    # Reproject each compact candidate into all S cameras: (N, 3) -> (N, S, 3).
    valid_hypotheses = hypotheses[batch_indices, hypothesis_indices]
    hypotheses_h = torch.cat([valid_hypotheses, torch.ones_like(valid_hypotheses[..., :1])], dim=-1)
    projected_h = torch.einsum("nc,sdc->nsd", hypotheses_h, projection_matrices)

    # Only finite projections in front of the camera can support a consensus.
    projection_depth = projected_h[..., 2]
    projection_valid = (projection_depth > eps) & torch.isfinite(projected_h).all(dim=-1)
    projected = projected_h[..., :2] / projection_depth.clamp_min(eps)[..., None]

    # Compare every projection with the observations belonging to the same
    # original batch row. Invalid projections receive infinite error.
    valid_reprojection_error = torch.linalg.vector_norm(projected - coords[batch_indices], dim=-1)
    valid_reprojection_error = torch.where(
        projection_valid,
        valid_reprojection_error,
        torch.full_like(valid_reprojection_error, float("inf")),
    )

    # A view supports the candidate only when it has positive observation
    # weight, a valid projection, and reprojection error below the threshold.
    valid_observations = weights[batch_indices] > 0.0
    valid_inliers = (
        valid_observations
        & projection_valid
        & (valid_reprojection_error <= reprojection_error_threshold)
    )

    # Scatter compact consensus results back to their original (B, H) slots.
    inliers[batch_indices, hypothesis_indices] = valid_inliers
    reprojection_error[batch_indices, hypothesis_indices] = valid_reprojection_error
    return inliers, reprojection_error


def select_best_triangulation_consensus(
    inliers: torch.Tensor,
    reprojection_error: torch.Tensor,
    min_inliers: int,
) -> torch.Tensor:
    """Select the strongest per-point consensus across triangulation hypotheses.

    Selection is independent for every point in the batch. For point ``b``,
    ``inliers[b, h, s]`` means that camera/view ``s`` supports its candidate
    3D point from hypothesis ``h``. It does not mean that camera ``s`` is
    globally accepted or rejected for every point.

    Candidates are ranked first by the number of supporting views. Candidates
    with equal support are ranked by their mean reprojection error over inlier
    views only. A winning consensus below ``min_inliers`` is rejected entirely.
    The returned mask therefore filters point-view observations: different
    points may reject different views, while the camera poses remain unchanged.

    Args:
        inliers: ``(B, H, S)`` per-candidate consensus masks.
        reprojection_error: ``(B, H, S)`` pixel reprojection errors.
        min_inliers: minimum accepted consensus size.

    Returns:
        ``(B, S)`` inlier mask for the winning candidate of each point.
    """
    assert inliers.ndim == 3 and inliers.dtype == torch.bool
    assert reprojection_error.shape == inliers.shape
    assert 1 <= min_inliers <= inliers.shape[-1]

    # Primary criterion: maximize per-point support across camera observations.
    support = inliers.sum(dim=-1)
    max_support = support.max(dim=-1, keepdim=True).values
    tied_for_max_support = support == max_support

    # Tie-breaker: among maximum-support hypotheses, minimize mean inlier error.
    mean_error = torch.where(inliers, reprojection_error, 0.0).sum(dim=-1) / support.clamp_min(1)
    tied_mean_error = mean_error.masked_fill(~tied_for_max_support, float("inf"))
    best_index = tied_mean_error.argmin(dim=-1)

    # Gather each point's winning view mask and support count.
    batch_index = torch.arange(inliers.shape[0], device=inliers.device)
    best_inliers = inliers[batch_index, best_index]
    best_support = support[batch_index, best_index]

    # Reject points without enough supporting views; masks remain per-point and
    # never remove or modify camera poses globally.
    return best_inliers & (best_support >= min_inliers)[:, None]


@torch.no_grad()
def select_triangulation_inliers(
    coords: torch.Tensor,
    weights: torch.Tensor,
    projection_matrices: torch.Tensor,
    n_hypotheses: int = 32,
    reprojection_error_threshold: float = 15.0,
    min_inliers: int = 2,
    eps: float = 1e-8,
    pair_selection_strategy: Literal["weight", "random"] = "weight",
) -> torch.Tensor:
    """Select per-point view inliers using detached two-view DLT hypotheses.

    The candidate with maximum consensus support is selected. Ties are broken
    by mean inlier reprojection error. If no candidate reaches ``min_inliers``,
    no views are returned for that point.

    Args:
        coords: ``(B, S, 2)`` pixel coordinates in ``(x, y)`` order.
        weights: ``(B, S)`` non-negative observation weights.
        projection_matrices: ``(S, 3, 4)`` camera projection matrices.
        n_hypotheses: number of two-view hypotheses per point.
        reprojection_error_threshold: maximum pixel L2 error for an inlier.
        min_inliers: minimum accepted consensus size.
        pair_selection_strategy: select view pairs by joint weight or uniformly
            at random without replacement.
        eps: numerical floor for homogeneous division.

    Returns:
        ``(B, S)`` detached inlier mask. Callers should refit with this mask
        and their original differentiable observations.
    """
    assert coords.ndim == 3 and coords.shape[-1] == 2
    assert weights.shape == coords.shape[:2]
    assert projection_matrices.shape == (coords.shape[1], 3, 4)
    assert coords.shape[1] >= 2
    assert n_hypotheses >= 1
    assert reprojection_error_threshold > 0.0
    assert 2 <= min_inliers <= coords.shape[1]
    assert pair_selection_strategy in ("weight", "random")
    assert eps > 0.0

    sampled_views, sampled_valid = sample_view_pairs(
        weights,
        n_hypotheses,
        pair_selection_strategy,
    )
    hypotheses, hypothesis_valid = triangulate_view_pairs(
        coords,
        weights,
        projection_matrices,
        sampled_views,
        sampled_valid,
        eps,
    )
    inliers, reprojection_error = evaluate_triangulation_consensus(
        hypotheses,
        hypothesis_valid,
        coords,
        weights,
        projection_matrices,
        reprojection_error_threshold,
        eps,
    )
    return select_best_triangulation_consensus(
        inliers,
        reprojection_error,
        min_inliers,
    )
