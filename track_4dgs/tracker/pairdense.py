from abc import abstractmethod
from collections.abc import Sequence
from typing import Optional

import torch

from .dense import AbstractDensePointTracker, DenseTrack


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
