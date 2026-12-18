from collections.abc import Sequence

import torch
import torch.nn.functional as F
from dot.models.dense_optical_tracking import DenseOpticalTracker
from dot.utils.torch import get_grid

from track_4dgs.tracker import AbstractViewPointTracker, Track

# https://github.com/yindaheng98/TrackerSplat/blob/main/trackersplat/motionestimator/point_tracker/dot.py
# ``dot`` is the original DOT initializer (CoTracker2). The other names swap that initializer.
# Config json files are downloaded into checkpoints with the weights.
MODELS = {
    "dot": (
        "checkpoints/cotracker2_patch_4_wind_8.json",
        "checkpoints/movi_f_cotracker2_patch_4_wind_8.pth",
    ),
    "cotracker3": (
        "checkpoints/cotracker3_wind_60.json",
        "checkpoints/scaled_offline.pth",
    ),
    "tapir": (
        "checkpoints/tapir.json",
        "checkpoints/panning_movi_e_tapir.pth",
    ),
    "bootstapir": (
        "checkpoints/bootstapir.json",
        "checkpoints/panning_movi_e_plus_bootstapir.pth",
    ),
}
ESTIMATOR_CONFIG = "checkpoints/raft_patch_8.json"
ESTIMATOR_CHECKPOINT = "checkpoints/cvo_raft_patch_8.pth"
REFINER_CONFIG = "checkpoints/raft_patch_4_alpha.json"
REFINER_CHECKPOINT = "checkpoints/movi_f_raft_patch_4_alpha.pth"
# TrackerSplat runs 1024 sparse tracks in one batch.
NUM_TRACKS = 1024
SIM_TRACKS = 1024


def resize_video(video: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Resize ``[B, T, C, H, W]`` so the estimator sees a multiple of 8.

    DOT's RAFT estimator returns flow on the next multiple of its patch size.
    A frame whose sides are not multiples of 8 makes that map disagree with
    the image, and motion-boundary sampling then fails.
    """
    batch, time, channels, src_h, src_w = video.shape
    if (src_h, src_w) == (height, width):
        return video
    flat = video.reshape(batch * time, channels, src_h, src_w)
    flat = F.interpolate(flat, size=(height, width), mode="bilinear", align_corners=True)
    return flat.reshape(batch, time, channels, height, width)


def resize_model(
        model: DenseOpticalTracker,
        height: int,
        width: int,
        device: torch.device,
        max_resolution: int | None = None,
) -> DenseOpticalTracker:
    """Point the fixed estimator and refiner grids at this frame size.

    Both sides are rounded down to a multiple of 8, matching TrackerSplat's
    ``rescale_factor=1`` path. The estimator patch is 8 and the refiner patch is 4.
    ``max_resolution`` caps the long side before that rounding. The refiner's
    correlation is quadratic in the feature-map area, so a 2MP frame does not
    fit on a 10GB GPU.
    """
    if max_resolution is not None and max(height, width) > max_resolution:
        scale = max_resolution / max(height, width)
        height = int(height * scale)
        width = int(width * scale)
    height = height // 8 * 8
    width = width // 8 * 8
    if height < 8 or width < 8:
        raise ValueError("DOTPointTracker needs both sides at least 8")
    model.resolution = [height, width]
    model.point_tracker.optical_flow_estimator.register_buffer(
        "coarse_grid", get_grid(height // 8, width // 8, device=device),
    )
    model.optical_flow_refiner.register_buffer(
        "coarse_grid", get_grid(height // 4, width // 4, device=device),
    )
    return model


def load_dot(model: str = "dot"):
    """Load one DOT variant.

    ``model`` is ``dot``, ``cotracker3``, ``tapir``, or ``bootstapir``.
    Estimator and refiner checkpoints stay the same for every variant.
    """
    if model not in MODELS:
        raise ValueError("Please choose from [dot, cotracker3, tapir, bootstapir]")
    tracker_config, tracker_path = MODELS[model]
    loaded = DenseOpticalTracker(
        tracker_config=tracker_config,
        tracker_path=tracker_path,
        estimator_config=ESTIMATOR_CONFIG,
        estimator_path=ESTIMATOR_CHECKPOINT,
        refiner_config=REFINER_CONFIG,
        refiner_path=REFINER_CHECKPOINT,
    )
    loaded.eval()
    return loaded


class DOTPointTracker(AbstractViewPointTracker):
    """Track queried points with DOT.

    Frames are RGB ``[3, H, W]`` tensors in ``[0, 1]`` and share one
    resolution. Query points are ``[x, y]`` pixels in their source frames.
    ``model`` selects the sparse initializer: ``dot`` (CoTracker2),
    ``cotracker3``, ``tapir``, or ``bootstapir``.

    One call runs ``tracks_for_queries``. DOT tracks 1024 sparse points,
    refines a dense flow from each source frame, and samples that flow at the
    queries. The working resolution follows the frame, rounded down to a
    multiple of 8, unless ``max_resolution`` caps the long side. Queries and
    predictions stay in the original pixel frame.

    DOT queries are ``[t, y, x]``. Returned tracks are ``[x, y, visibility]``.
    ``visibility`` and ``confidence`` are that score. The refiner thresholds
    it, so both are 0 or 1, and 1 on the source frame.
    """

    def __init__(self, model: str = "dot", max_resolution: int | None = None):
        if max_resolution is not None and max_resolution < 8:
            raise ValueError("max_resolution must be at least 8")
        self.model = load_dot(model)
        self.max_resolution = max_resolution
        self.device = torch.device("cpu")
        self.model.eval()

    def to(self, device) -> "DOTPointTracker":
        self.device = torch.device(device)
        self.model = self.model.to(self.device)
        self.model.eval()
        return self

    @torch.no_grad()
    def track_view(
            self,
            points: torch.Tensor,
            frame_indices: torch.Tensor,
            frames: Sequence[torch.Tensor]) -> Track:
        if any(frame.shape[0] != 3 for frame in frames):
            raise ValueError("DOTPointTracker expects RGB frames with shape [3, H, W]")
        if any(frame.shape[-2:] != frames[0].shape[-2:] for frame in frames):
            raise ValueError("DOTPointTracker expects all frames in a view to have the same resolution")
        if points.shape[0] == 0:
            raise ValueError("DOTPointTracker expects at least one query point")
        if int(frame_indices.min()) < 0 or int(frame_indices.max()) >= len(frames):
            raise ValueError("frame_indices must point at frames in the sequence")

        _, height, width = frames[0].shape
        self.model = resize_model(self.model, height, width, self.device, self.max_resolution)
        model_h, model_w = (int(value) for value in self.model.resolution)
        video = torch.stack([
            frame.detach().clamp(0, 1).to(device=self.device, dtype=torch.float32)
            for frame in frames
        ], dim=0).unsqueeze(0)
        video = resize_video(video, model_h, model_w)
        query_xy = points.to(device=self.device, dtype=torch.float32)
        query_xy = query_xy * query_xy.new_tensor([
            (model_w - 1) / (width - 1),
            (model_h - 1) / (height - 1),
        ])
        query_t = frame_indices.to(device=self.device, dtype=torch.float32)
        # submodules/dot/dot/models/dense_optical_tracking.py#L100-L104
        # query_points is [B, S, 3] as [t, y, x] in the original frame's pixels.
        query_points = torch.stack([query_t, query_xy[:, 1], query_xy[:, 0]], dim=-1).unsqueeze(0)
        prediction = self.model(
            {"video": video, "query_points": query_points},
            mode="tracks_for_queries",
            num_tracks=NUM_TRACKS,
            sim_tracks=SIM_TRACKS,
        )
        # dense_to_sparse_tracks writes [x, y, visibility] in original pixels.
        # submodules/dot/dot/models/dense_optical_tracking.py#L213-L216
        tracks = prediction["tracks"][0]
        pred = tracks[..., :2].to(device=points.device, dtype=points.dtype)
        pred = pred * pred.new_tensor([(width - 1) / (model_w - 1), (height - 1) / (model_h - 1)])
        visibility = tracks[..., 2].to(device=points.device, dtype=points.dtype).clamp(0, 1)
        return Track(
            points=pred,
            visibility=visibility,
            confidence=visibility.clone(),
            mask=torch.ones(visibility.shape, dtype=torch.bool, device=pred.device),
        )
