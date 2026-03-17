import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import cv2
import torch
import pyquaternion

from PIL import Image
from torch.utils.data import Dataset

from nerfstudio.data.dataparsers.pandaset_dataparser import PandaSetDataParserConfig
from nerfstudio.cameras.lidars import transform_points
from threedgrut.utils.logger import logger

from .camera_models import OpenCVPinholeCameraModelParameters, ShutterType
from .protocols import Batch, BoundedMultiViewDataset, DatasetVisualization
from .utils import create_camera_visualization, create_pixel_coords, get_center_and_diag, get_worker_id, pinhole_camera_rays

_ALL_CAMERAS = ("front", "front_left", "front_right", "back", "left", "right")

_ALLOWED_RIGID_CLASSES = (
    "Car",
    "Pickup Truck",
    "Medium-sized Truck",
    "Semi-truck",
    "Towed Object",
    "Motorcycle",
    "Other Vehicle - Construction Vehicle",
    "Other Vehicle - Uncommon",
    "Other Vehicle - Pedicab",
    "Emergency Vehicle",
    "Bus",
    "Personal Mobility Device",
    "Motorized Scooter",
    "Bicycle",
    "Train",
    "Trolley",
    "Tram / Subway",
)


@dataclass
class _FrameRecord:
    image_path: str
    pose: np.ndarray
    camera_idx: int
    frame_idx_per_camera: int
    frame_time: float
    fx: float
    fy: float
    cx: float
    cy: float


class PandasetDataset(Dataset, BoundedMultiViewDataset, DatasetVisualization):
    """PandaSet multi-camera dataset.

    Design goals:
    - High cohesion: data loading / split / intrinsics caching / trajectory extraction are separated.
    - Low coupling: no dependency on model internals; only returns unified Batch payload.
    """

    def __init__(
        self,
        path: str,
        device: str = "cuda",
        split: str = "train",
        test_split_interval: int = 8,
        sequence: str = "001",
        cameras: tuple[str, ...] = _ALL_CAMERAS,
        ray_jitter=None,
        load_cuboids: bool = True,
        downsample_factor: int = 1,
    ):
        self.path = path
        self.device = device
        self.split = split
        self.test_split_interval = test_split_interval
        self.sequence_name = sequence
        self.requested_cameras = cameras
        self.ray_jitter = ray_jitter
        self.load_cuboids = load_cuboids
        self.downsample_factor = max(1, int(downsample_factor))
        self.dataparser = PandaSetDataParserConfig(
            data=Path(path),
            sequence=sequence,
            cameras=tuple(cameras),
            add_missing_points=True,
            load_cuboids=load_cuboids).setup()
        self.train_dataparser_outputs = self.dataparser.get_dataparser_outputs(split="train")
        self.trajectories =  self.train_dataparser_outputs.metadata.get("trajectories")
        self.scene_box = self.train_dataparser_outputs.scene_box

        self._worker_gpu_cache: dict[int, dict[int, tuple[dict, torch.Tensor, torch.Tensor, str, torch.Tensor]]] = {}

        self.reload()

    def reload(self) -> None:
        self.intrinsics: dict[int, tuple[dict, torch.Tensor, torch.Tensor, str, torch.Tensor]] = {}
        self._camera_data: list[_FrameRecord] = []
        self._camera_name_to_idx: dict[str, int] = {}

        self._load_sequence()
        self._build_camera_frames()
        self._apply_split()
        self._build_camera_intrinsics()

        self.image_paths = np.array([f.image_path for f in self._camera_data], dtype=str)
        self.mask_paths = np.array([os.path.splitext(p)[0] + "_mask.png" for p in self.image_paths], dtype=str)
        self.poses = np.stack([f.pose for f in self._camera_data]).astype(np.float32)
        self.camera_centers = self.poses[:, :3, 3]
        self.camera_indices = np.array([f.camera_idx for f in self._camera_data], dtype=np.int32)

        self.center, self.length_scale, self.scene_bbox = self.compute_spatial_extents()
        _, diagonal = get_center_and_diag(self.camera_centers)
        self.cameras_extent = diagonal * 1.1
        self.n_frames = len(self._camera_data)

        self._worker_gpu_cache.clear()

    # ----------------------------- build pipeline -----------------------------

    def _load_sequence(self) -> None:
        try:
            from pandaset import DataSet  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("pandaset package is required. Install with `pip install pandaset`.") from exc

        dataset = DataSet(self.path)
        if self.sequence_name not in dataset.sequences():
            raise ValueError(f"PandaSet sequence '{self.sequence_name}' not found under '{self.path}'.")
        self.sequence = dataset[self.sequence_name]
        self.sequence.load()

    def _resolve_camera_names(self) -> list[str]:
        if len(self.requested_cameras) == 1 and self.requested_cameras[0] == "all":
            return list(_ALL_CAMERAS)
        unknown = [c for c in self.requested_cameras if c not in _ALL_CAMERAS]
        if unknown:
            raise ValueError(f"Unsupported cameras {unknown}. Supported: {_ALL_CAMERAS} or ('all',).")
        return list(self.requested_cameras)

    def _build_camera_frames(self) -> None:
        self.camera_names = self._resolve_camera_names()
        self._camera_name_to_idx = {name: i for i, name in enumerate(self.camera_names)}
        streams = {name: self.sequence.camera[f"{name}_camera"] for name in self.camera_names}
        n_frames = min(len(s.timestamps) for s in streams.values())

        for frame_idx in logger.track(range(n_frames), description=f"Load PandaSet ({self.split})", color="salmon1"):
            for camera_name in self.camera_names:
                stream = streams[camera_name]
                pose = _pandaset_pose_to_matrix(stream.poses[frame_idx])
                raw_path = str(stream._data_structure[frame_idx])
                image_path = self._resolve_image_path(raw_path)
                intr = stream.intrinsics
                self._camera_data.append(
                    _FrameRecord(
                        image_path=image_path,
                        pose=pose.astype(np.float32),
                        camera_idx=self._camera_name_to_idx[camera_name],
                        frame_idx_per_camera=frame_idx,
                        frame_time=float(stream.timestamps[frame_idx]),
                        fx=float(intr.fx),
                        fy=float(intr.fy),
                        cx=float(intr.cx),
                        cy=float(intr.cy),
                    )
                )

    def _apply_split(self) -> None:
        n = len(self._camera_data)
        if self.test_split_interval <= 0:
            return
        idx = np.arange(n)
        if self.split == "train":
            keep = np.mod(idx, self.test_split_interval) != 0
        else:
            keep = np.mod(idx, self.test_split_interval) == 0
        selected = np.where(keep)[0]
        self._camera_data = [self._camera_data[i] for i in selected]

    def _build_camera_intrinsics(self) -> None:
        by_camera_idx: dict[int, _FrameRecord] = {}
        for rec in self._camera_data:
            if rec.camera_idx not in by_camera_idx:
                by_camera_idx[rec.camera_idx] = rec

        for camera_idx, rec in by_camera_idx.items():
            with Image.open(rec.image_path) as im:
                width, height = im.size
            ds = self.downsample_factor
            width_ds = max(1, width // ds)
            height_ds = max(1, height // ds)
            fx = rec.fx / ds
            fy = rec.fy / ds
            cx = rec.cx / ds
            cy = rec.cy / ds

            u = np.tile(np.arange(width_ds), height_ds)
            v = np.arange(height_ds).repeat(width_ds)
            out_shape = (1, height_ds, width_ds, 3)
            cam_params = OpenCVPinholeCameraModelParameters(
                resolution=np.array([width_ds, height_ds], dtype=np.int64),
                shutter_type=ShutterType.GLOBAL,
                principal_point=np.array([cx, cy], dtype=np.float32),
                focal_length=np.array([fx, fy], dtype=np.float32),
                radial_coeffs=np.zeros((6,), dtype=np.float32),
                tangential_coeffs=np.zeros((2,), dtype=np.float32),
                thin_prism_coeffs=np.zeros((4,), dtype=np.float32),
            )
            rays_o, rays_d = pinhole_camera_rays(u, v, fx, fy, width_ds, height_ds, self.ray_jitter)
            pixel_coords = create_pixel_coords(width_ds, height_ds)
            self.intrinsics[camera_idx] = (
                cam_params.to_dict(),
                torch.tensor(rays_o, dtype=torch.float32).reshape(out_shape),
                torch.tensor(rays_d, dtype=torch.float32).reshape(out_shape),
                type(cam_params).__name__,
                pixel_coords,
            )

    # ------------------------------ path helpers ------------------------------

    def _resolve_image_path(self, raw_image_path: str) -> str:
        candidates: list[str] = [os.path.normpath(raw_image_path)]
        if not os.path.isabs(raw_image_path):
            candidates.append(os.path.normpath(os.path.join(self.path, raw_image_path)))

        dataset_basename = os.path.basename(os.path.normpath(self.path))
        prefix = dataset_basename + os.sep
        if raw_image_path.startswith(prefix):
            parent_dir = os.path.dirname(os.path.normpath(self.path))
            candidates.append(os.path.normpath(os.path.join(parent_dir, raw_image_path)))

        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(f"PandaSet image not found for '{raw_image_path}'. Tried: {candidates}")

    def _resolve_dataset_path(self, raw_path: str) -> str:
        """Resolve generic PandaSet file path (image/lidar)."""
        candidates: list[str] = [os.path.normpath(raw_path)]
        if not os.path.isabs(raw_path):
            candidates.append(os.path.normpath(os.path.join(self.path, raw_path)))
        if raw_path.endswith(".pkl"):
            candidates.extend([p + ".gz" for p in list(candidates)])

        dataset_basename = os.path.basename(os.path.normpath(self.path))
        prefix = dataset_basename + os.sep
        if raw_path.startswith(prefix):
            parent_dir = os.path.dirname(os.path.normpath(self.path))
            alt = os.path.normpath(os.path.join(parent_dir, raw_path))
            candidates.append(alt)
            if raw_path.endswith(".pkl"):
                candidates.append(alt + ".gz")

        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(f"PandaSet file not found for '{raw_path}'. Tried: {candidates}")

    def get_seed_points(self):
        points_in_world = []
        returning_masks = []
        for l2w, pc in zip(
            self.train_dataparser_outputs.metadata["lidars"].lidar_to_worlds,
            self.train_dataparser_outputs.metadata["point_clouds"]
        ):
            returning = pc[:, :3].norm(dim=-1) < self.train_dataparser_outputs.metadata["lidars"].valid_lidar_distance_threshold
            returning_masks.append(returning)
            points_in_world.append(transform_points(pc[returning, :3], l2w))
        points_in_world = torch.cat([pc_[:, :3] for pc_ in points_in_world], dim=0)

        if (
            "point_clouds_times" in self.train_dataparser_outputs.metadata
            and self.train_dataparser_outputs.metadata["point_clouds_times"] is not None
        ):
            points_in_world_times = torch.cat(
                [
                    t_[r_]
                    for t_, r_ in zip(
                        self.train_dataparser_outputs.metadata["point_clouds_times"], returning_masks
                    )
                ]
            )
        else:
            points_in_world_times = None
        
        if (
            "point_clouds_rgb" in self.train_dataparser_outputs.metadata
            and self.train_dataparser_outputs.metadata["point_clouds_rgb"] is not None
        ):
            points_in_world_rgb = torch.cat(
                [
                    c_[r_]
                    for c_, r_ in zip(
                        self.train_dataparser_outputs.metadata["point_clouds_rgb"], returning_masks
                    )
                ]
            )
        else:
            points_in_world_rgb = torch.rand_like(points_in_world) * 255
        seed_pts = (points_in_world, points_in_world_rgb, points_in_world_times)
        return seed_pts

    # ------------------------------- cpu->gpu --------------------------------

    def _lazy_worker_intrinsics_cache(self):
        worker_id = get_worker_id()
        if worker_id not in self._worker_gpu_cache:
            cache = {}
            for intr_id, (params, rays_o, rays_d, camera_name, pixel_coords) in self.intrinsics.items():
                cache[intr_id] = (
                    params,
                    rays_o.to(self.device, non_blocking=True),
                    rays_d.to(self.device, non_blocking=True),
                    camera_name,
                    pixel_coords.to(self.device, non_blocking=True),
                )
            self._worker_gpu_cache[worker_id] = cache
        return self._worker_gpu_cache[worker_id]

    # ----------------------------- dataset api --------------------------------

    @torch.no_grad()
    def compute_spatial_extents(self):
        camera_origins = torch.FloatTensor(self.poses[:, :3, 3])
        center = camera_origins.mean(dim=0)
        dists = torch.linalg.norm(camera_origins - center[None, :], dim=-1)
        mean_dist = torch.mean(dists)
        bbox_min = torch.min(camera_origins, dim=0).values
        bbox_max = torch.max(camera_origins, dim=0).values
        return center, mean_dist, (bbox_min, bbox_max)

    def get_scene_bbox(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.scene_bbox

    def get_scene_extent(self):
        return self.cameras_extent

    def get_observer_points(self):
        return self.camera_centers

    def get_poses(self) -> np.ndarray:
        return self.poses

    def get_intrinsics_idx(self, frame_idx: int):
        return int(self.camera_indices[frame_idx])

    def get_camera_idx(self, frame_idx: int) -> int:
        return int(self.camera_indices[frame_idx])

    def get_frames_per_camera(self) -> list[int]:
        counts = [0] * len(self.camera_names)
        for cidx in self.camera_indices:
            counts[int(cidx)] += 1
        return counts

    def get_camera_names(self) -> list[str]:
        return list(self.camera_names)

    def __len__(self) -> int:
        return self.n_frames

    def __getitem__(self, idx) -> dict:
        image_data = np.asarray(Image.open(self.image_paths[idx]).convert("RGB"))
        if self.downsample_factor > 1:
            h0, w0 = image_data.shape[:2]
            image_data = cv2.resize(
                image_data,
                (max(1, w0 // self.downsample_factor), max(1, h0 // self.downsample_factor)),
                interpolation=cv2.INTER_AREA,
            )
        h, w = image_data.shape[:2]
        rec = self._camera_data[idx]
        output = {
            "data": torch.tensor(image_data).reshape(1, h, w, 3),
            "pose": torch.tensor(rec.pose).unsqueeze(0),
            "intr": self.get_intrinsics_idx(idx),
            "camera_idx": self.get_camera_idx(idx),
            "frame_idx": idx,
            "frame_time": rec.frame_time,
        }
        mask_path = self.mask_paths[idx]
        if os.path.exists(mask_path):
            mask_np = np.array(Image.open(mask_path).convert("L"))
            if self.downsample_factor > 1:
                h0, w0 = mask_np.shape[:2]
                mask_np = cv2.resize(
                    mask_np,
                    (max(1, w0 // self.downsample_factor), max(1, h0 // self.downsample_factor)),
                    interpolation=cv2.INTER_NEAREST,
                )
            mask = torch.from_numpy(mask_np).reshape(1, h, w, 1)
            output["mask"] = mask
        return output

    def get_gpu_batch_with_intrinsics(self, batch):
        data = batch["data"][0].to(self.device, non_blocking=True) / 255.0
        pose = batch["pose"][0].to(self.device, non_blocking=True)
        intr = int(batch["intr"][0].item())

        worker_intrinsics = self._lazy_worker_intrinsics_cache()
        camera_params, rays_o, rays_d, camera_name, pixel_coords = worker_intrinsics[intr]
        sample = {
            "rgb_gt": data,
            "rays_ori": rays_o,
            "rays_dir": rays_d,
            "T_to_world": pose,
            f"intrinsics_{camera_name}": camera_params,
            "camera_idx": int(batch["camera_idx"][0].item()),
            "frame_idx": int(batch["frame_idx"][0].item()),
            "frame_time": _to_frame_time(batch.get("frame_time")) if "frame_time" in batch else None,
            "pixel_coords": pixel_coords,
        }
        if "mask" in batch:
            mask = batch["mask"][0].to(self.device, non_blocking=True) / 255.0
            sample["mask"] = (mask > 0.5).to(torch.float32)
        return Batch(**sample)

    def create_dataset_camera_visualization(self):
        cam_list = []
        for i_cam, pose in enumerate(self.poses):
            world_to_cam = np.linalg.inv(pose)
            camera_convention_rot = np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            world_to_cam = camera_convention_rot @ world_to_cam
            camera_id = self.get_intrinsics_idx(i_cam)
            intr, _, _, _, _ = self.intrinsics[camera_id]

            image_data = np.asarray(Image.open(self.image_paths[i_cam]).convert("RGB"))
            h, w = image_data.shape[:2]
            f_w = intr["focal_length"][0]
            f_h = intr["focal_length"][1]
            fov_w = 2.0 * np.arctan(0.5 * w / f_w)
            fov_h = 2.0 * np.arctan(0.5 * h / f_h)

            cam_list.append(
                {
                    "ext_mat": world_to_cam,
                    "w": w,
                    "h": h,
                    "fov_w": fov_w,
                    "fov_h": fov_h,
                    "rgb_img": image_data.reshape(h, w, 3) / np.float32(255.0),
                    "split": self.split,
                }
            )
        create_camera_visualization(cam_list)


def _to_frame_time(v) -> Optional[float]:
    """Extract frame_time from batch (handles tensor, list, or scalar from collate)."""
    if v is None:
        return None
    if isinstance(v, (list, tuple)) and len(v) > 0:
        v = v[0]
    if hasattr(v, "item"):
        return float(v.item())
    return float(v)


def _pandaset_pose_to_matrix(pose: dict) -> np.ndarray:
    translation = np.array(
        [pose["position"]["x"], pose["position"]["y"], pose["position"]["z"]], dtype=np.float32)
    quaternion = np.array(
        [pose["heading"]["w"], pose["heading"]["x"], pose["heading"]["y"], pose["heading"]["z"]], dtype=np.float32)
    pose = np.eye(4)
    pose[:3, :3] = pyquaternion.Quaternion(quaternion).rotation_matrix
    pose[:3, 3] = translation
    return pose
