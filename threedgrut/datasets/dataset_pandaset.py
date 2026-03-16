import os
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import cv2
import torch
import pyquaternion

from PIL import Image
from torch.utils.data import Dataset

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

        self._worker_gpu_cache: dict[int, dict[int, tuple[dict, torch.Tensor, torch.Tensor, str, torch.Tensor]]] = {}
        self._trajectories: list[dict[str, Any]] = []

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

        if self.load_cuboids and hasattr(self.sequence, "cuboids"):
            self._trajectories = self._get_actor_trajectories()
        else:
            self._trajectories = []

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

    # ------------------------------ trajectories ------------------------------

    def _get_actor_trajectories(self) -> list[dict[str, Any]]:
        cuboids: list[dict[str, Any]] = []
        n_frames = min(len(self.sequence.camera[f"{name}_camera"].timestamps) for name in self.camera_names)
        front_cam = self.sequence.camera.get("front_camera") or list(self.sequence.camera.values())[0]

        for i in range(n_frames):
            frame = self.sequence.cuboids[i]
            is_allowed = np.array([label in _ALLOWED_RIGID_CLASSES for label in frame["label"]])
            valid = (~np.array(frame["stationary"])) & is_allowed
            frame = frame[valid]
            if not len(frame):
                continue

            yaw = np.array(frame["yaw"], dtype=np.float32)
            rot = _yaw_to_rotation_matrix(yaw)
            pos = np.column_stack(
                [
                    np.array(frame["position.x"], dtype=np.float32),
                    np.array(frame["position.y"], dtype=np.float32),
                    np.array(frame["position.z"], dtype=np.float32),
                ]
            )
            dims = np.column_stack(
                [
                    np.array(frame["dimensions.x"], dtype=np.float32),
                    np.array(frame["dimensions.y"], dtype=np.float32),
                    np.array(frame["dimensions.z"], dtype=np.float32),
                ]
            )
            poses = np.eye(4, dtype=np.float32)[None].repeat(len(frame), axis=0)
            poses[:, :3, :3] = rot
            poses[:, :3, 3] = pos

            ts = float(front_cam.timestamps[i])
            sensor_ids = np.array(frame["cuboids.sensor_id"], dtype=np.int32)
            for j in range(len(frame)):
                cuboids.append(
                    {
                        "uuid": frame["uuid"].iloc[j] if hasattr(frame["uuid"], "iloc") else np.array(frame["uuid"])[j],
                        "label": np.array(frame["label"])[j],
                        "stationary": bool(np.array(frame["stationary"])[j]),
                        "sensor_ids": int(sensor_ids[j]),
                        "poses": poses[j],
                        "dims": dims[j],
                        "timestamps": np.array(ts, dtype=np.float64),
                    }
                )
        return _cuboids_to_trajectories(cuboids)

    def get_trajectories(self) -> list[dict[str, Any]]:
        return self._trajectories

    def get_seed_points_from_lidar(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return seed points from lidar as (points_world, colors_uint8, timestamps)."""
        if not hasattr(self.sequence, "lidar"):
            return None

        try:
            import pandas as pd
        except ImportError:
            logger.warning("pandas is required to read PandaSet lidar files.")
            return None

        streams = {name: self.sequence.camera[f"{name}_camera"] for name in self.camera_names}
        n_cam_frames = min(len(s.timestamps) for s in streams.values())
        n_lidar_frames = len(self.sequence.lidar._data_structure)
        n_frames = min(n_cam_frames, n_lidar_frames)
        front_cam = self.sequence.camera.get("front_camera") or list(self.sequence.camera.values())[0]

        points_world_list: list[np.ndarray] = []
        colors_list: list[np.ndarray] = []
        time_list: list[np.ndarray] = []

        for i in range(n_frames):
            try:
                lidar_path = self._resolve_dataset_path(str(self.sequence.lidar._data_structure[i]))
                arr = pd.read_pickle(lidar_path).values
                if arr.ndim != 2 or arr.shape[0] == 0:
                    continue

                xyz_lidar = np.asarray(arr[:, :3], dtype=np.float32)
                lidar_pose = _pandaset_pose_to_matrix(self.sequence.lidar.poses[i])
                xyz_world = xyz_lidar @ lidar_pose[:3, :3].T + lidar_pose[:3, 3]

                if arr.shape[1] >= 4:
                    intensity = np.clip(arr[:, 3], 0.0, 255.0).astype(np.uint8)
                    colors = np.stack([intensity, intensity, intensity], axis=1)
                else:
                    colors = np.full((xyz_world.shape[0], 3), 128, dtype=np.uint8)

                # Keep timestamps in the same time base as trajectories (front camera timestamps).
                t = float(front_cam.timestamps[i])
                ts = np.full((xyz_world.shape[0],), t, dtype=np.float64)

                points_world_list.append(xyz_world)
                colors_list.append(colors)
                time_list.append(ts)
            except Exception as exc:
                logger.warning(f"Skip lidar frame {i}: {exc}")
                continue

        if len(points_world_list) == 0:
            return None

        points_world = torch.from_numpy(np.concatenate(points_world_list, axis=0)).float()
        colors = torch.from_numpy(np.concatenate(colors_list, axis=0))
        timestamps = torch.from_numpy(np.concatenate(time_list, axis=0))
        logger.info(f"Loaded {points_world.shape[0]} seed points from lidar")
        return points_world, colors, timestamps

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


def _yaw_to_rotation_matrix(yaw: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    out = np.zeros((len(yaw), 3, 3), dtype=np.float32)
    out[:, 0, 0] = c
    out[:, 0, 1] = -s
    out[:, 1, 0] = s
    out[:, 1, 1] = c
    out[:, 2, 2] = 1
    return out


def _cuboids_to_trajectories(cuboids: list[dict[str, Any]]) -> list[dict[str, Any]]:
    traj_map: dict[str, list[dict[str, Any]]] = {}
    for cuboid in cuboids:
        if cuboid.get("sensor_ids", 0) == 1:
            continue  # keep behavior close to splatAD parser
        uid = str(cuboid["uuid"])
        traj_map.setdefault(uid, []).append(cuboid)

    out = []
    for _, items in traj_map.items():
        items = sorted(items, key=lambda x: float(x["timestamps"]))
        out.append(
            {
                "poses": torch.from_numpy(np.stack([x["poses"] for x in items])).float(),
                "timestamps": torch.from_numpy(np.stack([x["timestamps"] for x in items])),
                "dims": torch.from_numpy(np.array([x["dims"] for x in items], dtype=np.float32).max(axis=0)),
                "label": items[0]["label"],
                "stationary": items[0]["stationary"],
            }
        )
    return out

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

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Quick self-test for PandasetDataset.")
    parser.add_argument("--path", type=str, required=True, help="Path to PandaSet root (e.g. data/pandaset)")
    parser.add_argument("--sequence", type=str, default="001", help="Sequence id")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val"], help="Dataset split")
    parser.add_argument("--cameras", type=str, default="all", help="Comma-separated cameras or 'all'")
    parser.add_argument("--test-split-interval", type=int, default=8, help="Train/val split interval")
    parser.add_argument("--no-cuboids", action="store_true", help="Disable cuboid trajectory loading")
    parser.add_argument("--skip-gpu-batch", action="store_true", help="Skip get_gpu_batch_with_intrinsics check")
    args = parser.parse_args()

    cameras = tuple(_ALL_CAMERAS) if args.cameras == "all" else tuple(c.strip() for c in args.cameras.split(",") if c)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Building PandasetDataset for self-test ...")
    dataset = PandasetDataset(
        path=args.path,
        split=args.split,
        sequence=args.sequence,
        cameras=cameras,
        test_split_interval=args.test_split_interval,
        device=device,
        load_cuboids=not args.no_cuboids,
    )

    logger.info(
        f"Loaded frames={len(dataset)}, cameras={len(dataset.get_camera_names())}, "
        f"trajectories={len(dataset.get_trajectories())}"
    )
    logger.info(f"Scene extent={float(dataset.get_scene_extent()):.4f}")

    sample = dataset[0]
    logger.info(
        f"Sample keys={sorted(sample.keys())}, image_shape={tuple(sample['data'].shape)}, "
        f"camera_idx={sample['camera_idx']}, frame_time={sample.get('frame_time')}"
    )

    if not args.skip_gpu_batch:
        batch = {k: [v] for k, v in sample.items()}
        gpu_batch = dataset.get_gpu_batch_with_intrinsics(batch)
        logger.info(
            f"GPU batch rays_ori={tuple(gpu_batch.rays_ori.shape)}, rays_dir={tuple(gpu_batch.rays_dir.shape)}, "
            f"T_to_world={tuple(gpu_batch.T_to_world.shape)}"
        )
    logger.info("PandasetDataset self-test passed.")
