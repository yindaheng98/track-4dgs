"""One Panoptic sequence and the readers that build its HD cameras and body joints."""

import json
import os
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
import torch
from ..dexycb.trajectory import query_and_tracks_from_trajectories
from ..dataset.supervision import Supervision
from ..tracker import Track3D
from ..utils import full_proj_transform, opencv_undistort_grid, project_in_frustum, selected_frame_indices
from .body import sample_body_surface
from .frame import PanopticCameraSpec, PanopticFrame, PanopticFrames

BODY_JOINT_COUNT = 19
BODY_JOINT_NAMES = (
    "Neck",
    "Nose",
    "BodyCenter",
    "LShoulder",
    "LElbow",
    "LWrist",
    "LHip",
    "LKnee",
    "LAnkle",
    "RShoulder",
    "RElbow",
    "RWrist",
    "RHip",
    "RKnee",
    "RAnkle",
    "LEye",
    "LEar",
    "REye",
    "REar",
)
CENTIMETERS_TO_METERS = 0.01


@dataclass(frozen=True)
class PanopticCamera:
    """One HD camera. Translation is meters. Distortion is the OpenCV coefficient vector."""

    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple[float, ...]
    rotation: torch.Tensor
    translation: torch.Tensor


def scale_camera(camera: PanopticCamera, max_image_size: Optional[int] = None) -> PanopticCamera:
    """Shrink ``camera`` until its long side is at most ``max_image_size``.

    ``build_camera`` resizes with ``align_corners=False``, which sends source
    pixel ``u`` to ``(u + 0.5) * new / old - 0.5``. Focal lengths scale by
    ``new / old``. The principal point uses that same mapping. ``None``, and a
    camera that is already small enough, return the same camera. Each side
    stays at least 2.
    """

    if max_image_size is None or max(camera.width, camera.height) <= max_image_size:
        return camera
    scale = max_image_size / max(camera.width, camera.height)
    width = max(2, int(round(camera.width * scale)))
    height = max(2, int(round(camera.height * scale)))
    sx = width / camera.width
    sy = height / camera.height
    return replace(
        camera,
        width=width,
        height=height,
        fx=camera.fx * sx,
        fy=camera.fy * sy,
        cx=(camera.cx + 0.5) * sx - 0.5,
        cy=(camera.cy + 0.5) * sy - 0.5,
    )


def load_hd_cameras(sequence: str) -> list[PanopticCamera]:
    """Every HD camera in ``calibration_<sequence>.json``, sorted by name.

    VGA and Kinect entries are omitted: the body jsons are indexed at the HD frame rate.
    """

    name = os.path.basename(os.path.normpath(sequence))
    with open(os.path.join(sequence, f"calibration_{name}.json"), encoding="utf-8") as handle:
        payload = json.load(handle)
    selected = []
    seen = set()
    for camera in payload["cameras"]:
        if camera["type"] != "hd":
            continue
        name = str(camera["name"])
        if name in seen:
            raise ValueError(f"{sequence} lists HD camera {name} twice")
        seen.add(name)
        selected.append(camera)
    if not selected:
        raise ValueError(f"{sequence} has no HD cameras")
    selected.sort(key=lambda camera: str(camera["name"]))
    cameras = []
    for camera in selected:
        matrix = np.asarray(camera["K"], dtype=np.float64)
        rotation = np.asarray(camera["R"], dtype=np.float64)
        translation = np.asarray(camera["t"], dtype=np.float64).reshape(3)
        width, height = (int(value) for value in camera["resolution"])
        if matrix.shape != (3, 3) or rotation.shape != (3, 3):
            raise ValueError(f"{camera['name']} calibration is not 3x3")
        cameras.append(PanopticCamera(
            name=str(camera["name"]),
            width=width,
            height=height,
            fx=float(matrix[0, 0]),
            fy=float(matrix[1, 1]),
            cx=float(matrix[0, 2]),
            cy=float(matrix[1, 2]),
            distortion=tuple(float(value) for value in camera["distCoef"]),
            rotation=torch.tensor(rotation, dtype=torch.float32),
            translation=torch.tensor(translation * CENTIMETERS_TO_METERS, dtype=torch.float32),
        ))
    return cameras


def pose_frame_count(folder: str) -> list[int]:
    """HD frame indices of the ``body3DScene_XXXXXXXX.json`` files.

    The earliest file may be later than ``00000000.json``. The returned
    indices are sorted. Each value is the frame inside the HD video.
    """

    indices = []
    prefix = "body3DScene_"
    for name in os.listdir(folder):
        if not (name.startswith(prefix) and name.endswith(".json")):
            continue
        stem = name[len(prefix):-len(".json")]
        if stem.isdigit():
            indices.append(int(stem))
    if not indices:
        raise ValueError(f"{folder} has no body json")
    indices.sort()
    return indices


def read_bodies(path: str) -> dict[int, torch.Tensor]:
    """One frame: body id to ``(19, 4)`` joints.

    The first three columns are meters. The fourth is the dataset confidence.
    """

    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    bodies = {}
    for body in payload["bodies"]:
        person_id = int(body["id"])
        joints = torch.tensor(body["joints19"], dtype=torch.float32).reshape(-1, 4)
        if joints.shape != (BODY_JOINT_COUNT, 4):
            raise ValueError(
                f"{path} body {person_id} has shape {tuple(joints.shape)}, expected ({BODY_JOINT_COUNT}, 4)"
            )
        if person_id in bodies:
            raise ValueError(f"{path} lists body {person_id} twice")
        joints = joints.clone()
        joints[:, :3] *= CENTIMETERS_TO_METERS
        bodies[person_id] = joints
    return bodies


def load_body_tracks(
        cameras: list[PanopticCamera],
        frame_indices: list[int],
        pose_dir: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project the COCO-19 joints into every HD camera.

    People are the ids listed in every requested frame with a positive-confidence
    joint in each of them, concatenated in id order, so point ``person * 19 + joint``
    is the same joint in every view. A person missing from any frame is omitted,
    not filled with zeros. A joint is invalid when its confidence is not positive,
    it is behind the camera, or the pixel leaves the image. Pixels follow
    :func:`~track_4dgs.utils.project_in_frustum`, which is the OpenCV pixel
    minus one half.
    Result frame ``i`` is HD frame ``frame_indices[i]``, read from
    ``body3DScene_{frame_indices[i]:08d}.json``.
    Returns pixels ``(V, F, N, 2)``, a bool mask ``(V, F, N)``, and the joint
    positions ``(F, N, 3)`` in meters.
    Raises ``ValueError`` when the frames share nobody.
    """

    frames = [
        read_bodies(os.path.join(pose_dir, f"body3DScene_{frame_index:08d}.json"))
        for frame_index in frame_indices
    ]
    if not frames:
        raise ValueError(f"{pose_dir} has no frames")
    person_ids = sorted(
        person_id
        for person_id in {person_id for frame in frames for person_id in frame}
        if all(person_id in frame and bool((frame[person_id][:, 3] > 0).any()) for frame in frames)
    )
    if not person_ids:
        raise ValueError(f"{pose_dir} frames share no person")
    num_frames = len(frames)
    n_points = len(person_ids) * BODY_JOINT_COUNT
    xyz = torch.empty((num_frames, n_points, 3))
    present = torch.empty((num_frames, n_points), dtype=torch.bool)
    for frame_index, bodies in enumerate(frames):
        for person_index, person_id in enumerate(person_ids):
            joints = bodies[person_id]
            slot = slice(person_index * BODY_JOINT_COUNT, (person_index + 1) * BODY_JOINT_COUNT)
            xyz[frame_index, slot] = joints[:, :3]
            present[frame_index, slot] = joints[:, 3] > 0
    points = torch.full((len(cameras), num_frames, n_points, 2), -1.0)
    valid = torch.zeros((len(cameras), num_frames, n_points), dtype=torch.bool)
    for view_index, camera in enumerate(cameras):
        full_proj = full_proj_transform(
            camera.fx, camera.fy, camera.cx, camera.cy,
            camera.width, camera.height, camera.rotation, camera.translation,
        )
        for frame_index in range(num_frames):
            uv, in_frustum = project_in_frustum(xyz[frame_index], full_proj, camera.width, camera.height)
            seen = present[frame_index]
            points[view_index, frame_index, seen] = uv[seen]
            valid[view_index, frame_index, seen] = in_frustum[seen]
    return points, valid, xyz


@dataclass(frozen=True)
class PanopticSpec:
    """One Panoptic sequence. HD cameras and body joints are read in :meth:`load`.

    ``sequence`` contains ``calibration_<name>.json``,
    ``hdPose3d_stage1_coco19/body3DScene_XXXXXXXX.json``, and one HD video per
    camera at ``videos/hd_shared_crf20/hd_<camera>.mp4``.
    The number in ``body3DScene_XXXXXXXX.json`` is the HD video frame. The
    earliest file may be later than video frame 0.
    Joints are stored in centimeters and converted to meters.
    ``num_points`` is the number of tracks and defaults to 256.
    Every track is a sample on a ribbon 4 cm beside a bone, drawn with the
    same surface sampler as Harmony4D. The 19 body joints place those ribbons
    and are not tracks. Only people present in every selected frame are kept.
    A missing person is left out, not stored as a zero skeleton.
    A sample is kept when it projects into at least ``in_frustum_cameras``
    cameras and at least ``unoccluded_cameras`` of those cameras leave it unoccluded,
    then carried with that triangle.
    ``0`` disables that test.
    Track visibility is occlusion. The mask is true when the point is in front of the camera.
    ``inward_distance`` and ``outward_distance`` move a sample along the
    ribbon normal, in meters. ``occlusion_eps`` is the occlusion tolerance in
    meters.
    ``view_indices`` selects HD cameras after they are sorted by name.
    ``None`` keeps every HD camera. The listed order is the view order.
    Frames are ``range(frame_start, frame_end + 1, frame_step)`` into the body
    json frame list. ``frame_start`` defaults to 0. ``frame_end`` defaults to
    the last body json. ``frame_step`` defaults to 1.
    ``init_dataset_index`` indexes that range and is the query.
    ``max_image_size`` caps the long side of each image. A larger photo is
    scaled down with its intrinsics. ``None`` keeps the calibration resolution.
    """

    sequence: str
    frame_start: int = 0
    frame_end: Optional[int] = None
    frame_step: int = 1
    init_dataset_index: int = 0
    view_indices: Optional[tuple[int, ...]] = None
    num_points: int = 256
    in_frustum_cameras: int = 2
    unoccluded_cameras: int = 2
    inward_distance: float = 0.0
    outward_distance: float = 0.0
    occlusion_eps: float = 1e-2
    max_image_size: Optional[int] = None

    def __post_init__(self):
        if self.frame_step == 0:
            raise ValueError("frame_step must not be 0")
        if self.num_points < 1:
            raise ValueError("num_points must be positive")
        if self.inward_distance < 0 or self.outward_distance < 0:
            raise ValueError("inward_distance and outward_distance must be non-negative")
        if self.in_frustum_cameras < 0 or self.unoccluded_cameras < 0:
            raise ValueError("in_frustum_cameras and unoccluded_cameras must be non-negative")
        if self.occlusion_eps < 0:
            raise ValueError("occlusion_eps must be non-negative")
        if self.init_dataset_index < 0:
            raise ValueError("--init-dataset-index must index one frame")
        if self.view_indices is not None:
            if not self.view_indices:
                raise ValueError("view_indices must list at least one view")
            if any(index < 0 for index in self.view_indices):
                raise ValueError("view_indices must be non-negative")
            if len(set(self.view_indices)) != len(self.view_indices):
                raise ValueError("view_indices must not repeat a view")
        if self.max_image_size is not None and self.max_image_size < 2:
            raise ValueError("max_image_size must be at least 2")
        if self.frame_end is not None:
            n_frames = len(range(self.frame_start, self.frame_end + 1, self.frame_step))
            if self.init_dataset_index >= n_frames:
                raise ValueError("--init-dataset-index must index one frame")

    def load(self, device) -> Supervision:
        cameras = load_hd_cameras(self.sequence)
        if self.view_indices is not None:
            if any(index >= len(cameras) for index in self.view_indices):
                raise ValueError(f"view_indices is outside 0..{len(cameras) - 1}")
            cameras = [cameras[index] for index in self.view_indices]
        cameras = [scale_camera(camera, self.max_image_size) for camera in cameras]
        poses = os.path.join(self.sequence, "hdPose3d_stage1_coco19")
        frame_indices = pose_frame_count(poses)
        slots = selected_frame_indices(self.frame_start, self.frame_end, self.frame_step, len(frame_indices))
        if self.init_dataset_index >= len(slots):
            raise ValueError("--init-dataset-index must index one frame")
        selected = [frame_indices[slot] for slot in slots]
        grids = [
            opencv_undistort_grid(
                camera.width, camera.height, camera.fx, camera.fy, camera.cx, camera.cy, camera.distortion,
            )
            for camera in cameras
        ]
        panoptic_frames = []
        for slot in slots:
            specs = []
            for camera, grid in zip(cameras, grids, strict=True):
                specs.append(PanopticCameraSpec(
                    name=camera.name,
                    width=camera.width,
                    height=camera.height,
                    fx=camera.fx,
                    fy=camera.fy,
                    cx=camera.cx,
                    cy=camera.cy,
                    rotation=camera.rotation,
                    translation=camera.translation,
                    grid=grid,
                    video_path=os.path.join(
                        self.sequence, "videos", "hd_shared_crf20", f"hd_{camera.name}.mp4",
                    ),
                    frame_index=frame_indices[slot],
                ))
            panoptic_frames.append(PanopticFrame(specs, device=device))
        frames = PanopticFrames(panoptic_frames)
        _, _, xyz = load_body_tracks(cameras, selected, poses)
        people = xyz.shape[1] // BODY_JOINT_COUNT
        worlds, points, visibility, in_front = sample_body_surface(
            xyz.view(len(selected), people, BODY_JOINT_COUNT, 3),
            frames,
            self.init_dataset_index,
            self.num_points,
            self.in_frustum_cameras,
            self.unoccluded_cameras,
            self.inward_distance,
            self.outward_distance,
            self.occlusion_eps,
            device,
        )
        start_indices = torch.full(
            (points.shape[0], points.shape[2]),
            self.init_dataset_index,
            dtype=torch.int64,
            device=points.device,
        )
        query, tracks = query_and_tracks_from_trajectories(
            points,
            visibility,
            in_front,
            [camera.width for camera in cameras],
            [camera.height for camera in cameras],
            start_indices,
        )
        return Supervision(
            query=query,
            frames=frames,
            tracks=tracks,
            track3d=Track3D.from_xyz(worlds),
        )
