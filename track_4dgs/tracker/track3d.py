from collections.abc import Sequence
from dataclasses import dataclass
from typing import Union

import numpy as np
import torch
from gaussian_splatting import Camera
from gaussian_splatting.dataset import CameraDataset

from ..utils import triangulate, triangulate_ls, triangulate_ransac
from .tracker import Track, TrackFrame


@dataclass(frozen=True)
class Track3DFrame:
    """Triangulated points for one frame.

    ``points`` is ``[N, 3]`` world coordinates. ``errors`` is ``[N, 2*S]``
    solver residual, with zeros on invalid points. ``valid_mask`` is ``[N]``
    bool validity from the triangulation solve.
    """

    points: torch.Tensor
    errors: torch.Tensor
    valid_mask: torch.Tensor

    def __post_init__(self):
        if self.points.ndim != 2 or self.points.shape[-1] != 3:
            raise ValueError("Track3DFrame.points must have shape [N, 3]")
        if not torch.is_floating_point(self.points):
            raise TypeError("Track3DFrame.points must be a floating point tensor")
        if self.errors.ndim != 2:
            raise ValueError("Track3DFrame.errors must have shape [N, 2*S]")
        if self.errors.shape[0] != self.points.shape[0]:
            raise ValueError("Track3DFrame.errors must match Track3DFrame.points first dimension")
        if not torch.is_floating_point(self.errors):
            raise TypeError("Track3DFrame.errors must be a floating point tensor")
        if self.valid_mask.ndim != 1:
            raise ValueError("Track3DFrame.valid_mask must have shape [N]")
        if self.valid_mask.shape[0] != self.points.shape[0]:
            raise ValueError("Track3DFrame.valid_mask must match Track3DFrame.points first dimension")
        if self.valid_mask.dtype != torch.bool:
            raise TypeError("Track3DFrame.valid_mask must be a boolean tensor")

    def to(self, device) -> 'Track3DFrame':
        return Track3DFrame(
            points=self.points.to(device),
            errors=self.errors.to(device),
            valid_mask=self.valid_mask.to(device),
        )

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            points=self.points.detach().cpu().contiguous().numpy(),
            errors=self.errors.detach().cpu().contiguous().numpy(),
            valid_mask=self.valid_mask.detach().cpu().contiguous().numpy(),
        )

    @classmethod
    def load(cls, path: str, device="cpu") -> 'Track3DFrame':
        with np.load(path, allow_pickle=False) as data:
            return cls(
                points=torch.tensor(data["points"], device=device),
                errors=torch.tensor(data["errors"], device=device),
                valid_mask=torch.tensor(data["valid_mask"], device=device),
            )

    def __getitem__(self, index) -> 'Track3DFrame':
        return Track3DFrame(
            points=self.points[index],
            errors=self.errors[index],
            valid_mask=self.valid_mask[index],
        )

    @classmethod
    def observations(
            cls,
            tracks: Sequence[TrackFrame],
            cameras: Sequence[Camera]) -> tuple[torch.Tensor, torch.Tensor]:
        """Stack one frame of per-view tracks into solver inputs.

        ``tracks`` and ``cameras`` share one view order. Returns ``coords``
        ``[N, S, 2]`` and ``weights`` ``[N, S]``. Weight is
        ``visibility * confidence``. A view whose ``mask`` is false
        contributes weight 0. ``visibility`` may be bool or float.
        """
        if len(cameras) == 0:
            raise ValueError("cameras must not be empty")
        if len(tracks) != len(cameras):
            raise ValueError("tracks must contain one TrackFrame per camera")
        n_points = tracks[0].points.shape[0]
        if n_points == 0:
            raise ValueError("TrackFrame.points must not be empty")
        for track in tracks:
            if track.points.shape != (n_points, 2):
                raise ValueError(f"TrackFrame.points must have shape {(n_points, 2)}")
        coords = torch.stack([track.points for track in tracks], dim=1)
        visibility = torch.stack([track.visibility for track in tracks], dim=1)
        confidence = torch.stack([track.confidence for track in tracks], dim=1)
        mask = torch.stack([track.mask for track in tracks], dim=1)
        score = visibility.to(dtype=confidence.dtype) * confidence
        weights = torch.where(mask, score, torch.zeros_like(score))
        return coords, weights

    @classmethod
    def from_tracks_ls(
            cls,
            tracks: Sequence[TrackFrame],
            cameras: Sequence[Camera],
            **kwargs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Triangulate one frame with weighted linear least squares.

        ``kwargs`` are forwarded to :func:`~track_4dgs.utils.triangulate_ls`.
        Returns solver ``points`` ``[V, 3]``, ``errors`` ``[V, 2*S]``, and
        ``valid_mask`` ``[N]``.
        """
        coords, weights = cls.observations(tracks, cameras)
        return triangulate_ls(coords, weights, cameras, **kwargs)

    @classmethod
    def from_tracks_dlt(
            cls,
            tracks: Sequence[TrackFrame],
            cameras: Sequence[Camera],
            **kwargs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Triangulate one frame with weighted DLT.

        ``kwargs`` are forwarded to :func:`~track_4dgs.utils.triangulate`.
        Returns solver ``points`` ``[V, 3]``, ``errors`` ``[V, 2*S]``, and
        ``valid_mask`` ``[N]``.
        """
        coords, weights = cls.observations(tracks, cameras)
        return triangulate(coords, weights, cameras, **kwargs)

    @classmethod
    def from_tracks_ransac(
            cls,
            tracks: Sequence[TrackFrame],
            cameras: Sequence[Camera],
            **kwargs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Triangulate one frame with RANSAC inlier selection and DLT.

        ``kwargs`` are forwarded to :func:`~track_4dgs.utils.triangulate_ransac`.
        Returns solver ``points`` ``[V, 3]``, ``errors`` ``[V, 2*S]``, and
        ``valid_mask`` ``[N]``.
        """
        coords, weights = cls.observations(tracks, cameras)
        return triangulate_ransac(coords, weights, cameras, **kwargs)
