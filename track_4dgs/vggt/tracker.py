import os
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from vggt.models.vggt import VGGT

from track_4dgs.tracker import AbstractViewPointTracker, Track

RESOLUTION = 518


def compute_square_padding(H: int, W: int) -> tuple[int, int, int, int]:
    """Compute center padding `(left, right, top, bottom)` to make an image square."""
    max_dim = max(H, W)
    pad_top = (max_dim - H) // 2
    pad_left = (max_dim - W) // 2
    pad_bottom = max_dim - H - pad_top
    pad_right = max_dim - W - pad_left
    return pad_left, pad_right, pad_top, pad_bottom


def padding_square(img: torch.Tensor, target_resolution: int = 1024) -> torch.Tensor:
    """Center-pad to square + bicubic resize, matching the official VGGT
    ``load_and_preprocess_images_square``.

    Args:
        img: (C, H, W) tensor in [0, 1].
        target_resolution: output square size (default 1024).

    Returns:
        (C, target_resolution, target_resolution) tensor.
    """
    _, H, W = img.shape
    pad_left, pad_right, pad_top, pad_bottom = compute_square_padding(H, W)
    square = F.pad(img, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)

    return F.interpolate(
        square.unsqueeze(0),
        size=(target_resolution, target_resolution),
        mode='bicubic',
        align_corners=False,
        antialias=True,
    ).clamp_(0, 1).squeeze(0)


def points_to_square(points: torch.Tensor, H: int, W: int, square_size: int = RESOLUTION) -> torch.Tensor:
    """Map original image pixel coordinates into the padded square image."""
    pad_left, _, pad_top, _ = compute_square_padding(H, W)
    scale = square_size / max(H, W)
    offset = points.new_tensor([pad_left, pad_top])
    return (points + offset) * scale


def points_from_square(points: torch.Tensor, H: int, W: int, square_size: int = RESOLUTION) -> torch.Tensor:
    """Map padded square image coordinates back to original image pixels."""
    pad_left, _, pad_top, _ = compute_square_padding(H, W)
    scale = max(H, W) / square_size
    offset = points.new_tensor([pad_left, pad_top])
    return points * scale - offset


def load_vggt(checkpoint: str = "checkpoints/vggt_1B_commercial.pt") -> VGGT:
    if os.path.isfile(checkpoint):
        model = VGGT()
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
    else:
        model = VGGT.from_pretrained("facebook/VGGT-1B")
    return model


class VGGTPointTracker(AbstractViewPointTracker):
    """Track queried points with VGGT TrackHead.

    Frames are expected to be RGB ``[3, H, W]`` tensors in ``[0, 1]`` and query
    points use pixel coordinates ``[x, y]`` in the original frame resolution.

    ``visibility`` and ``confidence`` are independent sigmoid scores in
    ``(0, 1)``. Confidence is trained as ``P(error < 3 px)``.

    ``batch_size`` chunks query points after the aggregator and DPT feature
    extractor. ``None`` tracks every point in one call.
    """

    def __init__(
            self,
            checkpoint: str = "checkpoints/vggt_1B_commercial.pt",
            img_load_resolution: int = 1024,
            iters: int = 4,
            batch_size: int | None = None):
        if batch_size is not None and batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self.model = load_vggt(checkpoint)
        self.model.eval()
        self.img_load_resolution = img_load_resolution
        self.iters = iters
        self.batch_size = batch_size
        self.device = torch.device("cpu")

    def to(self, device) -> 'VGGTPointTracker':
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
            raise ValueError("VGGTPointTracker expects RGB frames with shape [3, H, W]")
        assert torch.all(frame_indices == 0), "VGGT TrackHead expects query points from the first frame"
        images = frames

        # 1. Preprocess each image: center-pad + bicubic to img_load_resolution
        # 2. Bilinear down to 518 (matches run_VGGT), then feed to aggregator
        frames = []
        orig_sizes = []
        for img in images:
            square = padding_square(img, self.img_load_resolution)
            if square.shape[-2:] != (RESOLUTION, RESOLUTION):
                square = F.interpolate(
                    square.unsqueeze(0),
                    size=(RESOLUTION, RESOLUTION),
                    mode='bilinear',
                    align_corners=False,
                ).squeeze(0)
            frames.append(square)
            orig_sizes.append(img.shape[1:])
        batch = torch.stack(frames).unsqueeze(0)
        device = batch.device
        dtype = (
            torch.bfloat16
            if device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] >= 8
            else torch.float16
        )
        with torch.amp.autocast("cuda", dtype=dtype):
            aggregated_tokens_list, ps_idx = self.model.aggregator(batch)

        # 3. DPT features once, then track query points in batches.
        H, W = orig_sizes[0]
        query_points = points_to_square(points, H, W).unsqueeze(0)
        head = self.model.track_head
        tracks, visibilities, confidences = [], [], []
        with torch.amp.autocast("cuda", enabled=False):
            feature_maps = head.feature_extractor(aggregated_tokens_list, batch, ps_idx)
            point_count = query_points.shape[1]
            step = point_count if self.batch_size is None else self.batch_size
            for start in range(0, point_count, step):
                end = min(start + step, point_count)
                track_list, vis, conf = head.tracker(
                    query_points=query_points[:, start:end],
                    fmaps=feature_maps,
                    iters=self.iters,
                )
                tracks.append(track_list[-1])
                visibilities.append(vis)
                confidences.append(conf)
        points = torch.cat(tracks, dim=2).squeeze(0)
        visibility = torch.cat(visibilities, dim=2).squeeze(0)
        confidence = torch.cat(confidences, dim=2).squeeze(0)

        # 4. Restore original pixel coordinates for each image
        track_points = []
        for i, (H, W) in enumerate(orig_sizes):
            track_points.append(points_from_square(points[i], H, W))
        track_points = torch.stack(track_points)

        return Track(
            points=track_points,
            visibility=visibility,
            confidence=confidence,
            mask=torch.ones(visibility.shape, dtype=torch.bool, device=track_points.device),
        )
