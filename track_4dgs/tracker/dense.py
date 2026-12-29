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

    ``flow`` is ``[T, 2, h, w]`` with channels ``(dx, dy)`` in the stored
    map's pixels. ``h`` and ``w`` are that map size, which may be the
    model's working resolution. ``height`` and ``width`` are the source
    frame size that query pixels refer to. ``visibility`` and
    ``confidence`` are optional ``[T, h, w]`` maps. A missing map is 1 at
    every query point. The source frame itself is included.
    """

    flow: torch.Tensor
    visibility: Optional[torch.Tensor] = None
    confidence: Optional[torch.Tensor] = None
    height: Optional[int] = None
    width: Optional[int] = None

    def __post_init__(self):
        flow = self.flow
        if flow.ndim != 4 or flow.shape[1] != 2:
            raise ValueError("DenseTrack.flow must have shape [T, 2, h, w]")
        time, _, map_height, map_width = flow.shape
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

    def __len__(self) -> int:
        """Number of frames in this dense correspondence."""
        return int(self.flow.shape[0])

    def __getitem__(self, index) -> "DenseTrack":
        """Select frames along the time dimension.

        An integer index keeps a single frame and restores the leading time
        axis, so the result is still a :class:`DenseTrack` with ``T = 1``.
        """
        flow = self.flow[index]
        visibility = None if self.visibility is None else self.visibility[index]
        confidence = None if self.confidence is None else self.confidence[index]
        if flow.ndim == 3:
            flow = flow.unsqueeze(0)
            if visibility is not None:
                visibility = visibility.unsqueeze(0)
            if confidence is not None:
                confidence = confidence.unsqueeze(0)
        return DenseTrack(
            flow=flow,
            visibility=visibility,
            confidence=confidence,
            height=self.height,
            width=self.width,
        )

    @property
    def flow_full_resolution(self) -> torch.Tensor:
        """``flow`` on the source grid, with ``(dx, dy)`` in source pixels."""
        flow = self.flow
        _, _, map_height, map_width = flow.shape
        if (map_height, map_width) != (self.height, self.width):
            flow = F.interpolate(
                flow, size=(self.height, self.width),
                mode="bilinear", align_corners=False,
            )
        return flow * flow.new_tensor([
            self.width / map_width,
            self.height / map_height,
        ]).view(1, 2, 1, 1)

    @property
    def visibility_full_resolution(self) -> Optional[torch.Tensor]:
        """``visibility`` on the source grid, or ``None`` if the map is missing."""
        visibility = self.visibility
        if visibility is None:
            return None
        if visibility.shape[-2:] == (self.height, self.width):
            return visibility
        return F.interpolate(
            visibility.unsqueeze(1), size=(self.height, self.width),
            mode="bilinear", align_corners=False,
        ).squeeze(1)

    @property
    def confidence_full_resolution(self) -> Optional[torch.Tensor]:
        """``confidence`` on the source grid, or ``None`` if the map is missing."""
        confidence = self.confidence
        if confidence is None:
            return None
        if confidence.shape[-2:] == (self.height, self.width):
            return confidence
        return F.interpolate(
            confidence.unsqueeze(1), size=(self.height, self.width),
            mode="bilinear", align_corners=False,
        ).squeeze(1)

    def sample(self, points: torch.Tensor) -> Track:
        """Sample this dense correspondence at query ``points`` ``[N, 2]`` (x, y).

        ``points`` are pixels in the source frame. Returns a :class:`Track`
        over every frame. Sampled flow is scaled from the stored map into
        source pixels, then added to the query. A missing visibility or
        confidence map is 1.
        """
        if points.ndim != 2 or points.shape[-1] != 2:
            raise ValueError("points must have shape [N, 2]")
        if len(self) != 1:
            tracks = [self[index].sample(points) for index in range(len(self))]
            return Track(
                points=torch.cat([track.points for track in tracks]),
                visibility=torch.cat([track.visibility for track in tracks]),
                confidence=torch.cat([track.confidence for track in tracks]),
                mask=torch.cat([track.mask for track in tracks]),
            )
        flow = self.flow
        visibility = self.visibility
        confidence = self.confidence
        _, _, map_height, map_width = flow.shape
        displacement = sample_dense(flow.squeeze(0), points, self.height, self.width)
        displacement = displacement * displacement.new_tensor([
            self.width / map_width,
            self.height / map_height,
        ])
        pred = points.to(device=displacement.device, dtype=torch.float32) + displacement
        ones = torch.ones(1, points.shape[0], device=points.device, dtype=points.dtype)
        visibility = ones if visibility is None else sample_dense(
            visibility.squeeze(0), points, self.height, self.width
        ).squeeze(-1).to(ones).unsqueeze(0)
        confidence = ones if confidence is None else sample_dense(
            confidence.squeeze(0), points, self.height, self.width
        ).squeeze(-1).to(ones).unsqueeze(0)
        return Track(
            points=pred.unsqueeze(0).to(device=points.device, dtype=points.dtype),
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
        frame. Displacements are in the stored map's pixels. The maps may
        keep the model's working resolution.
        """
        raise NotImplementedError
