from collections.abc import Sequence

from gaussian_splatting.dataset import CameraDataset
from gaussian_splatting.camera import Camera

from ..registry import build_point_tracker
from ..tracker import AbstractPointTracker, TrackFrame, Query, Track, Track3D, Track3DFrame


class TrackedCameraDataset(CameraDataset):
    """CameraDataset wrapper that attaches per-camera track results."""

    def __init__(
            self,
            dataset: CameraDataset,
            track_views: Sequence[TrackFrame],
            track3d: Track3DFrame | None = None):
        if len(track_views) != len(dataset):
            raise ValueError("track_views must have the same length as dataset")
        self.dataset = dataset
        self.track_views = list(track_views)
        self.track3d = track3d

    @property
    def __class__(self):
        return self.dataset.__class__

    def __getattr__(self, name):
        return getattr(self.dataset, name)

    def to(self, device) -> 'TrackedCameraDataset':
        self.dataset = self.dataset.to(device)
        self.track_views = [track.to(device) for track in self.track_views]
        if self.track3d is not None:
            self.track3d = self.track3d.to(device)
        return self

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx) -> Camera:
        camera = self.dataset[idx]
        custom_data = {
            **camera.custom_data,
            "track": self.track_views[idx],
        }
        if self.track3d is not None:
            custom_data["track3d"] = self.track3d
        return camera._replace(custom_data=custom_data)


class CameraDatasetTracker:
    """Run a point tracker and attach tracks to camera datasets."""

    def __init__(self, tracker: AbstractPointTracker):
        self.tracker = tracker

    def to(self, device) -> 'CameraDatasetTracker':
        self.tracker = self.tracker.to(device)
        return self

    def __call__(
            self,
            query: Query,
            frames: Sequence[CameraDataset]) -> list[TrackedCameraDataset]:
        """Track points for a frame-major collection of camera datasets.

        ``query`` is view-major: one row per camera/view.
        ``frames`` is frame-major: one CameraDataset per frame, and
        each dataset is expected to contain cameras/views in the same order as
        ``query``.  The return value keeps the frame-major layout.
        """
        frames = list(frames)
        if len(frames) == 0:
            return []

        view_tracks = self.tracker(query, frames)
        return self.attach_view_tracks(frames, view_tracks)

    @staticmethod
    def attach_view_tracks(
            frames: Sequence[CameraDataset],
            view_tracks: Sequence[Track],
            track3d: Track3D | None = None) -> list[TrackedCameraDataset]:
        """Attach one view track onto each camera of each frame dataset."""
        return [
            TrackedCameraDataset(
                dataset=dataset,
                track_views=[view_track[frame_idx] for view_track in view_tracks],
                track3d=None if track3d is None else track3d[frame_idx],
            )
            for frame_idx, dataset in enumerate(frames)
        ]


def build_camera_dataset_tracker(
        tracker_name: str,
        device: str,
        tracker_configs: dict = {},
) -> CameraDatasetTracker:
    """Build a camera-dataset tracker from a registered point tracker."""
    tracker = build_point_tracker(tracker_name, **tracker_configs)
    return CameraDatasetTracker(tracker).to(device)
