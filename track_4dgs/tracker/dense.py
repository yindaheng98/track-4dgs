from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .singleview import AbstractViewPointTracker
from .tracker import Track


def sample_dense(
        field: torch.Tensor,
        points: torch.Tensor,
        height: Optional[int] = None,
        width: Optional[int] = None) -> torch.Tensor:
    """Bilinear-sample ``field`` at pixel coordinates ``points``.

    ``field`` is ``[C, h, w]`` or ``[h, w]``. ``points`` is ``[N, 2]`` as
    ``(x, y)``. ``height`` and ``width`` are the pixel frame those points
    refer to; they default to the field size. The result is ``[N, C]``
    (``C`` is 1 for a ``[h, w]`` map).
    """
    if field.ndim == 2:
        field = field.unsqueeze(0)
    _, field_height, field_width = field.shape
    height = field_height if height is None else int(height)
    width = field_width if width is None else int(width)
    points = points.to(device=field.device, dtype=torch.float32)
    grid = torch.stack([
        (points[:, 0] + 0.5) / width,
        (points[:, 1] + 0.5) / height,
    ], dim=-1)
    grid = grid.mul(2).sub(1).view(1, 1, -1, 2)
    sampled = F.grid_sample(
        field.float().unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return sampled[0, :, 0].transpose(0, 1)


@dataclass(frozen=True)
class DenseTrack:
    """Dense correspondence from one source frame to every frame.

    ``flow`` is ``[T, 2, h, w]`` with channels ``(dx, dy)`` in the source
    image's pixel frame. ``h`` and ``w`` are the stored map size, which may
    be the model's working resolution. ``height`` and ``width`` are the
    source frame size that query pixels refer to. ``visibility`` and
    ``confidence`` are optional ``[T, h, w]`` maps. A missing map is 1 at
    every query point. The source frame itself is included.
    """

    flow: torch.Tensor
    visibility: Optional[torch.Tensor] = None
    confidence: Optional[torch.Tensor] = None
    height: Optional[int] = None
    width: Optional[int] = None

    def __post_init__(self):
        if self.flow.ndim != 4 or self.flow.shape[1] != 2:
            raise ValueError("DenseTrack.flow must have shape [T, 2, h, w]")
        time, _, map_height, map_width = self.flow.shape
        height = map_height if self.height is None else int(self.height)
        width = map_width if self.width is None else int(self.width)
        if height <= 0 or width <= 0:
            raise ValueError("DenseTrack height and width must be positive")
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "width", width)
        for name, field in (("visibility", self.visibility), ("confidence", self.confidence)):
            if field is None:
                continue
            if field.ndim == 3 and tuple(field.shape) == (time, map_height, map_width):
                continue
            raise ValueError(f"DenseTrack.{name} must have shape [{time}, {map_height}, {map_width}]")

    def sample(self, points: torch.Tensor) -> Track:
        """Sample this dense correspondence at query ``points`` ``[N, 2]`` (x, y).

        ``points`` are pixels in the source frame. Returns a :class:`Track`
        over every frame. Predicted points are the query plus the sampled
        flow. A missing visibility or confidence map is 1.
        """
        if points.ndim != 2 or points.shape[-1] != 2:
            raise ValueError("points must have shape [N, 2]")
        displacement = torch.stack([
            sample_dense(flow, points, self.height, self.width) for flow in self.flow
        ])
        pred = points.to(device=displacement.device, dtype=torch.float32) + displacement
        ones = torch.ones(self.flow.shape[0], points.shape[0], device=points.device, dtype=points.dtype)
        visibility = ones if self.visibility is None else torch.stack([
            sample_dense(frame, points, self.height, self.width).squeeze(-1) for frame in self.visibility
        ]).to(ones)
        confidence = ones if self.confidence is None else torch.stack([
            sample_dense(frame, points, self.height, self.width).squeeze(-1) for frame in self.confidence
        ]).to(ones)
        return Track(
            points=pred.to(device=points.device, dtype=points.dtype),
            visibility=visibility,
            confidence=confidence,
            mask=torch.ones(ones.shape, dtype=torch.bool, device=points.device),
        )


class AbstractDensePointTracker(AbstractViewPointTracker):
    """Point tracker that samples a dense correspondence from each source frame.

    :meth:`track_dense` predicts one dense map from a source frame to every
    frame. :meth:`track_view` calls it once per queried source, then samples
    that map with :meth:`DenseTrack.sample`.
    """

    @torch.no_grad()
    def track_view(
            self,
            points: torch.Tensor,
            frame_indices: torch.Tensor,
            frames: Sequence[torch.Tensor]) -> Track:
        name = type(self).__name__
        if any(frame.ndim != 3 or frame.shape[0] != 3 for frame in frames):
            raise ValueError(f"{name} expects RGB frames with shape [3, H, W]")
        if points.shape[0] == 0:
            raise ValueError(f"{name} expects at least one query point")
        if int(frame_indices.min()) < 0 or int(frame_indices.max()) >= len(frames):
            raise ValueError("frame_indices must point at frames in the sequence")

        frame_indices = frame_indices.to(device=points.device, dtype=torch.long)
        n_frames = len(frames)
        pred = points.new_zeros((n_frames, points.shape[0], 2))
        visibility = points.new_ones((n_frames, points.shape[0]))
        confidence = points.new_ones((n_frames, points.shape[0]))

        for source_index in torch.unique(frame_indices).tolist():
            selected = frame_indices == source_index
            sampled = self.track_dense(frames, int(source_index)).sample(points[selected])
            pred[:, selected] = sampled.points
            visibility[:, selected] = sampled.visibility
            confidence[:, selected] = sampled.confidence

        return Track(
            points=pred,
            visibility=visibility,
            confidence=confidence,
            mask=torch.ones(visibility.shape, dtype=torch.bool, device=points.device),
        )

    @abstractmethod
    def track_dense(
            self,
            frames: Sequence[torch.Tensor],
            source_index: int) -> DenseTrack:
        """Predict a dense correspondence from ``frames[source_index]`` to every frame.

        Frames are RGB ``[3, H, W]``. The returned flow includes the source
        frame. Displacements are in that frame's pixels. The stored maps may
        keep the model's working resolution.
        """
        raise NotImplementedError


class AbstractPairDensePointTracker(AbstractDensePointTracker):
    """Dense tracker that matches one source frame to each other frame.

    :meth:`track_pair_dense` predicts one pair. :meth:`track_dense` calls it for
    every other frame and stacks the maps. The source frame is zero flow.
    """

    def track_dense(
            self,
            frames: Sequence[torch.Tensor],
            source_index: int) -> DenseTrack:
        source = frames[source_index]
        height, width = source.shape[-2:]
        flow, visibility, confidence = [], [], []
        for index, frame in enumerate(frames):
            if index == source_index:
                flow.append(None)
                visibility.append(None)
                confidence.append(None)
                continue
            pair_flow, pair_visibility, pair_confidence = self.track_pair_dense(source, frame)
            assert pair_flow.ndim == 3 and pair_flow.shape[0] == 2
            pair_hw = tuple(pair_flow.shape[-2:])
            if pair_visibility is not None:
                assert pair_visibility.ndim == 2 and tuple(pair_visibility.shape) == pair_hw
            if pair_confidence is not None:
                assert pair_confidence.ndim == 2 and tuple(pair_confidence.shape) == pair_hw
            flow.append(pair_flow)
            visibility.append(pair_visibility)
            confidence.append(pair_confidence)
        if all(item is None for item in flow):
            flow = source.new_zeros(1, 2, height, width)
        else:
            flow[source_index] = torch.zeros_like(next(item for item in flow if item is not None))
            flow = torch.stack(flow)
        if all(item is None for item in visibility):
            visibility = None
        else:
            visibility[source_index] = torch.ones_like(next(item for item in visibility if item is not None))
            visibility = torch.stack(visibility)
        if all(item is None for item in confidence):
            confidence = None
        else:
            confidence[source_index] = torch.ones_like(next(item for item in confidence if item is not None))
            confidence = torch.stack(confidence)
        return DenseTrack(flow=flow, visibility=visibility, confidence=confidence, height=height, width=width)

    @abstractmethod
    def track_pair_dense(
            self,
            source: torch.Tensor,
            target: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Predict one dense correspondence from ``source`` to ``target``.

        Returns ``flow`` ``[2, h, w]`` with displacements in the source
        frame's pixels, and optional ``visibility`` and ``confidence`` maps
        ``[h, w]``. ``h`` and ``w`` may be the model's working resolution.
        """
        raise NotImplementedError
