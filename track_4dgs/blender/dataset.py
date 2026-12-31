"""Build supervision by rendering stills from a blend file."""

from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import torch
from gaussian_splatting.camera import Camera, build_camera
from gaussian_splatting.utils import focal2fov

from ..dataset import AbstractGroupArgsDataset, AbstractLazyLoadDataset, Supervision
from ..tracker import Query, Track, Track3D
from ..utils import project_frames, sample_c2ws
from .kernels import SurfaceBinding, project_visibility, sample_near_surface, track_bind_points
from .render_server import RenderServer
from .tracker import BlenderPointTracker
from .workers import RenderRequest


# OpenCV camera (+Z forward, +Y down) to Blender camera (-Z forward, +Y up).
BLENDER_FROM_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


@dataclass(frozen=True, kw_only=True)
class BlenderScene:
    """One blend file and how to film it.

    This is not a :class:`~track_4dgs.dataset.PointSampleSpec`.
    :meth:`load` returns one :class:`~track_4dgs.dataset.supervision.Supervision` of the sampled surface binding.
    A :class:`~track_4dgs.dataset.PointSampleSpec` reads the query in :meth:`~track_4dgs.dataset.PointSampleSpec.load_query` and tracks it when ``tracker`` is set.

    Construction records the arguments. ``blender`` is the Blender executable.
    ``render_server`` is attached by :class:`BlenderDataset`.
    :meth:`load` renders on the device it is given.
    """

    blend: str
    frame_start: int = 1
    frame_end: Optional[int] = None
    frame_step: Optional[int] = None
    init_dataset_index: int = 0
    n_cameras: int
    height: int
    width: int
    focal: float
    center: tuple[float, float, float]
    radius: tuple[float, float]
    axis: tuple[float, float]
    cap_angle: tuple[float, float]
    spacing: tuple[float, float]
    num_points: int
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(42), compare=False, hash=False)
    retries: int = 8
    in_frustum_cameras: int = 0
    unoccluded_cameras: int = 0
    inward_distance: float = 0.0
    outward_distance: float = 0.0
    blender: str = "blender"
    render_server: Optional[RenderServer] = None

    def __post_init__(self):
        if self.frame_step == 0:
            raise ValueError("frame_step must not be 0")
        if self.height <= 0 or self.width <= 0 or self.focal <= 0:
            raise ValueError("height, width, and focal must be positive")
        if self.inward_distance < 0 or self.outward_distance < 0:
            raise ValueError("inward and outward distances must be non-negative")
        if self.in_frustum_cameras < 0 or self.unoccluded_cameras < 0:
            raise ValueError("in_frustum_cameras and unoccluded_cameras must be non-negative")
        if self.retries < 1:
            raise ValueError("retries must be positive")
        if self.init_dataset_index < 0:
            raise ValueError("--init-dataset-index must index one Blender frame")
        if self.frame_end is not None and self.frame_step is not None:
            n_frames = len(range(self.frame_start, self.frame_end + 1, self.frame_step))
            if self.init_dataset_index >= n_frames:
                raise ValueError("--init-dataset-index must index one Blender frame")

    def load_tracker(self, device) -> BlenderPointTracker:
        """Export this blend's evaluated meshes."""

        return BlenderPointTracker(
            self.blend, blender=self.blender,
            frame_start=self.frame_start, frame_end=self.frame_end, frame_step=self.frame_step,
        ).to(device)

    def camera(self, c2w: torch.Tensor, device) -> Camera:
        """One 3DGS camera for this OpenCV pose. The image is filled in later."""

        w2c = torch.linalg.inv(c2w.detach().to(dtype=torch.float32))
        return build_camera(
            image_height=self.height,
            image_width=self.width,
            FoVx=focal2fov(self.focal, self.width),
            FoVy=focal2fov(self.focal, self.height),
            R=w2c[:3, :3].contiguous(),
            T=w2c[:3, 3].contiguous(),
            device=device,
        )

    def render_camera(self, camera: Camera, c2w: torch.Tensor, frame: int, device) -> Camera:
        """Render one still and attach it to ``camera``."""

        if self.render_server is None:
            raise ValueError("render_server is unset")
        pose = c2w.detach().cpu().numpy().astype(np.float64) @ BLENDER_FROM_OPENCV
        reply = self.render_server.render(RenderRequest(
            blend=self.blend, frame=frame, width=self.width, height=self.height, focal=float(self.focal), c2w=pose,
        ))
        rgb = torch.from_numpy(np.ascontiguousarray(reply.rgb)).permute(2, 0, 1).to(device=device, dtype=torch.float32)
        return camera._replace(ground_truth_image=rgb)

    def sample_cameras(self, tracker: BlenderPointTracker, device) -> list[list[Camera]]:
        """Sample the views and render one still per view and frame.

        Returns one still per view for each exported frame.
        The view count may be smaller than ``n_cameras``.
        The draw continues ``rng``.
        """

        frame_numbers = range(tracker.frame_start, tracker.frame_end + 1, tracker.frame_step)
        c2ws = sample_c2ws(
            self.n_cameras, self.center, self.radius, self.axis,
            self.cap_angle, self.spacing, device, self.rng)
        cameras = [self.camera(c2ws[view_index], device) for view_index in range(int(c2ws.shape[0]))]
        return [
            [self.render_camera(cameras[view_index], c2ws[view_index], frame, device) for view_index in range(len(cameras))]
            for frame in frame_numbers
        ]

    def sample_points(self, tracker: BlenderPointTracker, frames: Sequence[list[Camera]]) -> tuple[Query, SurfaceBinding]:
        """Sample a surface binding on the init frame and project it into ``frames``."""

        n_frames = tracker.n_frames
        if self.init_dataset_index >= n_frames:
            raise ValueError("--init-dataset-index must index one Blender frame")
        posed = [obj_verts[self.init_dataset_index] for obj_verts in tracker.verts]
        binding = sample_near_surface(
            posed, tracker.faces, frames[self.init_dataset_index],
            self.num_points, self.in_frustum_cameras, self.unoccluded_cameras,
            self.inward_distance, self.outward_distance,
            tracker.occlusion_eps, str(tracker.device))
        frame_indices = torch.full((binding.xyz.shape[0],), self.init_dataset_index, dtype=torch.long, device=binding.xyz.device)
        return Query.from_projection(binding.xyz, frames, frame_indices), binding

    def load(self, device) -> Supervision:
        """Render stills and replay the sampled surface binding into tracks.

        The mesh export supplies posed vertices. Tracks do not call the point tracker.
        :func:`~track_4dgs.blender.kernels.track_bind.track_bind_points` applies the packed face, barycentric weights, and normal offset on every frame.
        :func:`~track_4dgs.blender.kernels.visibility.project_visibility` reports occlusion from each camera.
        :func:`~track_4dgs.utils.project_frames` turns the world positions into pixels.
        Track visibility is that occlusion. The mask is true when the point is in front of the camera.
        The bound triangle is not an occluder.
        Returns one :class:`~track_4dgs.dataset.supervision.Supervision`.
        ``tracks`` holds one :class:`~track_4dgs.tracker.tracker.Track` per view.
        ``track3d`` stores the posed world points.
        ``confidence`` is one.
        A ``ValueError`` from the camera or point sample draws another pose from ``rng``.
        ``retries`` draws are tried. It defaults to 8.
        The last ``ValueError`` is raised when every draw fails.
        """

        tracker = self.load_tracker(device)
        with torch.no_grad():
            for attempt in range(self.retries):
                try:
                    frames = self.sample_cameras(tracker, device)
                    query, binding = self.sample_points(tracker, frames)
                    break
                except ValueError:
                    if attempt + 1 == self.retries:
                        raise
            worlds, world_verts, scene_faces, _face_owner = track_bind_points(
                tracker.verts, tracker.faces, frames, binding,
            )
            visibility = project_visibility(
                frames, worlds, world_verts, scene_faces, tracker.occlusion_eps, str(tracker.device),
                ignore_face=binding.face,
            )
            points, in_front = project_frames(worlds, frames, in_front=True)
            n_views, n_frames, n_points, _ = points.shape
            confidence = points.new_ones((n_views, n_frames, n_points))
            tracks = [
                Track(
                    points=points[view_index],
                    visibility=visibility[view_index],
                    confidence=confidence[view_index],
                    mask=in_front[view_index],
                )
                for view_index in range(n_views)
            ]
            return Supervision(
                query=query,
                frames=frames,
                tracks=tracks,
                track3d=Track3D.from_xyz(worlds),
            )


class BlenderDataset(AbstractLazyLoadDataset[BlenderScene], AbstractGroupArgsDataset):
    """One deferred blend per ``--blend``.

    This is not an :class:`~track_4dgs.dataset.track_point.AbstractPointTrackerDataset`.
    :meth:`__getitem__` replays the sampled surface binding. It does not call ``tracker(query, frames)``.

    :meth:`from_args` records specs. :meth:`__init__` starts one
    :class:`~track_4dgs.blender.render_server.RenderServer`, stores it on this dataset,
    and attaches the same server to every scene.
    """

    arg_group_starters = ("--blend",)

    def __init__(self, *scenes: BlenderScene, blender: str = "blender"):
        self.render_server = RenderServer(blender)
        super().__init__(*(replace(scene, blender=blender, render_server=self.render_server) for scene in scenes))

    @staticmethod
    def add_group_argument(parser: ArgumentParser) -> ArgumentParser:
        """Register one ``--blend`` group's flags on ``parser`` and return ``parser``."""
        parser.add_argument("--blend", required=True, type=str, metavar="FILE", help="Blend file for one sample.")
        parser.add_argument("--frame_start", type=int, metavar="START", default=1, help="First absolute Blender frame for this blend. Defaults to 1.")
        parser.add_argument("--frame_end", type=int, metavar="END", default=None, help="Last absolute Blender frame for this blend. Defaults to the blend scene.")
        parser.add_argument("--frame_step", type=int, metavar="STEP", default=None, help="Frame step for this blend. Defaults to the blend scene.")
        parser.add_argument("--init-dataset-index", type=int, metavar="INDEX", default=0, help="Index into range(frame_start, frame_end + 1, frame_step) for the mesh the query is sampled on. Defaults to 0.")
        return parser

    @staticmethod
    def add_common_argument(parser: ArgumentParser) -> ArgumentParser:
        """Register the cameras sampled around every blend and return ``parser``."""
        parser.add_argument("--n-cameras", required=True, type=int)
        parser.add_argument("--height", required=True, type=int)
        parser.add_argument("--width", required=True, type=int)
        parser.add_argument("--focal", required=True, type=float, help="Focal length in pixels. fx = fy, principal point at the image center.")
        parser.add_argument("--center", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z"), help="Shell center and look-at point.")
        parser.add_argument("--radius", type=float, nargs=2, default=(10.0, 12.0), metavar=("MIN", "MAX"))
        parser.add_argument("--axis", type=float, nargs=2, default=(0.0, 90.0), metavar=("AZIMUTH", "ELEVATION"), help="Cap axis direction in degrees. Azimuth 0 points along +X; elevation 90 points straight up.")
        parser.add_argument("--cap-angle", type=float, nargs=2, default=(0.0, 90.0), metavar=("MIN", "MAX"), help="Band edges in degrees from the cap axis. 0 90 is the upper hemisphere when elevation is 90.")
        parser.add_argument("--spacing", type=float, nargs=2, default=(10.0, 45.0), metavar=("MIN", "MAX"), help="Angle in degrees between a camera and its nearest neighbor.")
        parser.add_argument("--num-points", default=256, type=int)
        parser.add_argument("--seed", default=42, type=int, help="Seed for the camera-pose generator. Defaults to 42.")
        parser.add_argument("--retries", default=8, type=int, help="How many camera draws to try when a pose does not leave enough points. Defaults to 8.")
        parser.add_argument("--in-frustum-cameras", default=2, type=int, help="Keep a point only when it projects into at least this many cameras. 0 disables this test.")
        parser.add_argument("--unoccluded-cameras", default=2, type=int, help="Keep a point only when at least this many of the cameras that contain it leave it unoccluded. 0 disables this test.")
        parser.add_argument("--inward-distance", default=0.0, type=float, help="How far points may move into the mesh along the face normal, in world units.")
        parser.add_argument("--outward-distance", default=0.0, type=float, help="How far points may move out of the mesh along the face normal, in world units.")
        parser.add_argument("--blender", default="blender", type=str)
        return parser

    @staticmethod
    def spec_from_args(common_args: Namespace, group_args: Namespace) -> BlenderScene:
        """One :class:`BlenderScene` for this ``--blend`` group.

        Does not open the blend. :meth:`BlenderScene.load` does that.
        """
        return BlenderScene(
            blend=group_args.blend,
            frame_start=group_args.frame_start,
            frame_end=group_args.frame_end,
            frame_step=group_args.frame_step,
            init_dataset_index=group_args.init_dataset_index,
            n_cameras=common_args.n_cameras,
            height=common_args.height,
            width=common_args.width,
            focal=common_args.focal,
            center=tuple(common_args.center),
            radius=tuple(common_args.radius),
            axis=tuple(common_args.axis),
            cap_angle=tuple(common_args.cap_angle),
            spacing=tuple(common_args.spacing),
            num_points=common_args.num_points,
            rng=np.random.default_rng(common_args.seed),
            retries=common_args.retries,
            in_frustum_cameras=common_args.in_frustum_cameras,
            unoccluded_cameras=common_args.unoccluded_cameras,
            inward_distance=common_args.inward_distance,
            outward_distance=common_args.outward_distance,
            blender=common_args.blender,
        )

    @classmethod
    def parse_known_group_chunk(cls, argv: list[str] = []) -> tuple[Namespace, list[str]]:
        """Parse one blend file and its frame range.

        Frames are ``range(frame_start, frame_end + 1, frame_step)``.
        ``frame_start`` defaults to 1. ``frame_end`` and ``frame_step`` default to the blend scene.
        ``--init-dataset-index`` defaults to 0.
        """
        parser = ArgumentParser(allow_abbrev=False)
        cls.add_group_argument(parser)
        return parser.parse_known_args(argv)

    @classmethod
    def parse_known_common_argv(cls, argv: list[str] = []) -> tuple[Namespace, list[str]]:
        """Parse the cameras sampled around each blend."""
        parser = ArgumentParser(allow_abbrev=False)
        cls.add_common_argument(parser)
        return parser.parse_known_args(argv)

    @classmethod
    def from_args(cls, common_args: Namespace, *group_args: Namespace) -> 'BlenderDataset':
        """One deferred blend per ``--blend``. The mesh is exported in :meth:`__getitem__`."""
        assert group_args, "at least one --blend is required"
        scenes = tuple(cls.spec_from_args(common_args, group) for group in group_args)
        return cls(*scenes, blender=common_args.blender)
