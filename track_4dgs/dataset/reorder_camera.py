import os
from typing import List, Optional

from gaussian_splatting.dataset import CameraDataset, JSONCameraDataset, TrainableCameraDataset
from gaussian_splatting.dataset.colmap import ColmapCameraDataset
from gaussian_splatting.prepare import prepare_dataset


def image_path(dataset: CameraDataset, idx: int) -> str:
    # ColmapCameraDataset and JSONCameraDataset keep the path on camera_specs.
    # Reading it here skips dataset[idx], which would call load() and decode the image.
    # TrainableCameraDataset only wraps those cameras, so unwrap .cameras and use the same path.
    # ReorderedCameraDataset uses index_map, then the same lookup.
    # Any other dataset still reads ground_truth_image_path from the loaded camera.
    if isinstance(dataset, ReorderedCameraDataset):
        return image_path(dataset.dataset, dataset.index_map[idx])
    if isinstance(dataset, TrainableCameraDataset):
        return image_path(dataset.cameras, idx)
    if isinstance(dataset, ColmapCameraDataset):
        return dataset.camera_specs[idx].image_path
    if isinstance(dataset, JSONCameraDataset):
        return dataset.camera_specs[idx]["ground_truth_image_path"]
    return dataset[idx].ground_truth_image_path


def relative_path(path: str, root: str) -> str:
    try:
        rel_path = os.path.relpath(path, root)
    except ValueError:
        rel_path = path
    return os.path.normcase(os.path.normpath(rel_path))


class ReorderedCameraDataset(CameraDataset):
    def __init__(
        self,
        dataset: CameraDataset,
        dataset_source: str,
        reference: CameraDataset,
        reference_source: str,
    ):
        self.dataset = dataset
        assert len(dataset) == len(reference), \
            "ReorderedCameraDataset requires dataset and reference to have the same length."
        dataset_image_paths = [image_path(dataset, idx) for idx in range(len(dataset))]
        reference_image_paths = [image_path(reference, idx) for idx in range(len(reference))]
        # find_matching_index: each reference path selects the dataset camera
        # whose path is the same relative to its source. Paths are already resolved above.
        self.index_map = []
        for reference_image_path in reference_image_paths:
            rel_reference = relative_path(reference_image_path, reference_source)
            for idx, dataset_image_path in enumerate(dataset_image_paths):
                if relative_path(dataset_image_path, dataset_source) == rel_reference:
                    self.index_map.append(idx)
                    break
            else:
                raise ValueError(f"No camera in dataset matches relative path: {rel_reference}")
        assert sorted(self.index_map) == list(range(len(dataset))), \
            "ReorderedCameraDataset requires dataset and reference to be in one-to-one correspondence."

    @property
    def __class__(self):
        return self.dataset.__class__

    def __getattr__(self, name):
        return getattr(self.dataset, name)

    def to(self, device) -> "ReorderedCameraDataset":
        self.dataset = self.dataset.to(device)
        return self

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx):
        return self.dataset[self.index_map[idx]]


def prepare_datasets(
        sources: List[str], device: str,
        trainable_camera: bool = False, load_cameras: Optional[List[str]] = None, load_mask=True, load_depth=True,
        cache_size: int = 2 ** 16,
        reorder_reference_idx: Optional[int] = None,
) -> List[CameraDataset]:
    """Load cameras for all sources and optionally align them to a reference.

    When reorder_reference_idx is provided, every returned dataset is reordered
    to match that dataset. Otherwise datasets keep their original order.
    """
    assert len(sources) > 0, "sources must not be empty"
    if reorder_reference_idx is not None:
        assert 0 <= reorder_reference_idx < len(sources), "reorder_reference_idx must point to one of the sources"

    load_cameras = load_cameras if load_cameras is not None else [None] * len(sources)
    assert len(load_cameras) == len(sources), "len(load_cameras) must equal len(sources)"
    datasets = [
        prepare_dataset(
            source=source, device=device,
            trainable_camera=trainable_camera, load_camera=load_camera,
            load_mask=load_mask, load_depth=load_depth,
            cache_size=cache_size,
        )
        for source, load_camera in zip(sources, load_cameras)
    ]
    if reorder_reference_idx is None:
        return datasets

    reorder_reference = datasets[reorder_reference_idx]
    reference_source = sources[reorder_reference_idx]
    return [
        ReorderedCameraDataset(
            dataset=dataset,
            dataset_source=source,
            reference=reorder_reference,
            reference_source=reference_source,
        )
        for dataset, source in zip(datasets, sources)
    ]
