import os
from typing import Optional

import numpy as np
import cv2
import torch

from PIL import Image
from torch.utils.data import Dataset

from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs
from nerfstudio.cameras.lidars import transform_points

from .camera_models import OpenCVPinholeCameraModelParameters, ShutterType
from .protocols import Batch, BoundedMultiViewDataset, DatasetVisualization
from .utils import create_camera_visualization, create_pixel_coords, get_center_and_diag, get_worker_id, pinhole_camera_rays

class PandasetDataset(Dataset, BoundedMultiViewDataset, DatasetVisualization):
    """PandaSet multi-camera dataset.

    Design goals:
    - High cohesion: data loading / split / intrinsics caching / trajectory extraction are separated.
    - Low coupling: no dependency on model internals; only returns unified Batch payload.
    """

    def __init__(
        self,
        dataparser_outputs: DataparserOutputs,
        device: str = "cuda",
        split: str = "train",
        ray_jitter=None,
        downsample_factor: int = 1,
    ):
        self.device = device
        self.split = split
        self.ray_jitter = ray_jitter
        self.downsample_factor = max(1, int(downsample_factor))
        self.dataparser_outputs = dataparser_outputs
        self.trajectories = self.dataparser_outputs.metadata.get("trajectories")
        self.scene_box = self.dataparser_outputs.scene_box

        self._worker_gpu_cache: dict[
            int, dict[tuple[int, int, int], tuple[dict, torch.Tensor, torch.Tensor, str, torch.Tensor]]
        ] = {}

        self.reload()

    def reload(self) -> None:
        self.cameras = self.dataparser_outputs.cameras
        # get camera poses
        poses_3x4 = self.cameras.camera_to_worlds.detach().cpu().numpy().astype(np.float32)
        self.poses = np.repeat(np.eye(4, dtype=np.float32)[None, ...], poses_3x4.shape[0], axis=0)
        self.poses[:, :3, :4] = poses_3x4
        
        self.camera_centers = self.poses[:, :3, 3]
        self.camera_indices = self.cameras.metadata["sensor_idxs"].squeeze(-1).detach().cpu().numpy().astype(np.int32)
        self.camera_names = self._build_camera_names()

        self.center, self.length_scale, self.scene_bbox = self.compute_spatial_extents()
        _, diagonal = get_center_and_diag(self.camera_centers)
        self.cameras_extent = diagonal * 1.1

        self._worker_gpu_cache.clear()

    def _build_camera_names(self) -> list[str]:
        idx_to_name = self.dataparser_outputs.metadata.get("sensor_idx_to_name", {})
        unique_camera_idxs = sorted(np.unique(self.camera_indices).tolist())
        return [str(idx_to_name.get(int(idx), f"camera_{int(idx)}")) for idx in unique_camera_idxs]

    def get_seed_points(self):
        points_in_world = []
        returning_masks = []
        metadata = self.dataparser_outputs.metadata
        for l2w, pc in zip(
            metadata["lidars"].lidar_to_worlds,
            metadata["point_clouds"]
        ):
            returning = pc[:, :3].norm(dim=-1) < metadata["lidars"].valid_lidar_distance_threshold
            returning_masks.append(returning)
            points_in_world.append(transform_points(pc[returning, :3], l2w))
        points_in_world = torch.cat([pc_[:, :3] for pc_ in points_in_world], dim=0)

        if (
            "point_clouds_times" in metadata
            and metadata["point_clouds_times"] is not None
        ):
            points_in_world_times = torch.cat(
                [
                    t_[r_]
                    for t_, r_ in zip(
                        metadata["point_clouds_times"], returning_masks
                    )
                ]
            )
        else:
            points_in_world_times = None
        
        if (
            "point_clouds_rgb" in metadata
            and metadata["point_clouds_rgb"] is not None
        ):
            points_in_world_rgb = torch.cat(
                [
                    c_[r_]
                    for c_, r_ in zip(
                        metadata["point_clouds_rgb"], returning_masks
                    )
                ]
            )
        else:
            points_in_world_rgb = torch.rand_like(points_in_world) * 255
        seed_pts = (points_in_world, points_in_world_rgb, points_in_world_times)
        return seed_pts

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

    def get_camera_idx(self, frame_idx: int) -> int:
        return int(self.camera_indices[frame_idx])

    def get_frames_per_camera(self) -> list[int]:
        unique_camera_idxs = sorted(np.unique(self.camera_indices).tolist())
        return [int((self.camera_indices == cidx).sum()) for cidx in unique_camera_idxs]

    def get_camera_names(self) -> list[str]:
        return list(self.camera_names)

    def __len__(self) -> int:
        return len(self.dataparser_outputs.image_filenames)

    def __getitem__(self, idx) -> dict:
        camera = self.dataparser_outputs.cameras[idx]
        metadata = camera.metadata

        W, H = int(camera.width.item()), int(camera.height.item())
        image_path = self.dataparser_outputs.image_filenames[idx]
        pil_image = Image.open(image_path)
        image = np.array(pil_image, dtype=np.uint8)
        image = torch.from_numpy(image.astype("float32") / 255.0)
        image = image[:H]
        image = image[:, :W]
        output = {
            "data": image,
            "intrinsic": camera.get_intrinsics_matrices(),
            "pose": torch.from_numpy(self.poses[idx]),
            "frame_idx": torch.tensor([idx], dtype=torch.int32),
            "camera_idx": metadata["sensor_idxs"],
            "frame_time": camera.times,
        }
        return output

    def get_gpu_batch_with_intrinsics(self, batch):
        data = batch["data"][0].to(self.device, non_blocking=True)
        pose = batch["pose"][0].to(self.device, non_blocking=True)
        frame_idx = int(batch["frame_idx"][0].item())
        camera_idx = int(batch["camera_idx"][0].item())
        frame_time = float(batch["frame_time"][0].item())

        worker_id = get_worker_id()
        worker_intrinsics = self._worker_gpu_cache.setdefault(worker_id, {})

        image_height, image_width = data.shape[0], data.shape[1]
        cache_key = (camera_idx, image_height, image_width)

        if cache_key not in worker_intrinsics:
            fx = float(batch["intrinsic"][0, 0, 0].item())
            fy = float(batch["intrinsic"][0, 1, 1].item())
            cx = float(batch["intrinsic"][0, 0, 2].item())
            cy = float(batch["intrinsic"][0, 1, 2].item())

            u = np.tile(np.arange(image_width), image_height)
            v = np.arange(image_height).repeat(image_width)
            out_shape = (1, image_height, image_width, 3)
            cam_params = OpenCVPinholeCameraModelParameters(
                resolution=np.array([image_width, image_height], dtype=np.int64),
                shutter_type=ShutterType.GLOBAL,
                principal_point=np.array([cx, cy], dtype=np.float32),
                focal_length=np.array([fx, fy], dtype=np.float32),
                radial_coeffs=np.zeros((6,), dtype=np.float32),
                tangential_coeffs=np.zeros((2,), dtype=np.float32),
                thin_prism_coeffs=np.zeros((4,), dtype=np.float32),
            )
            rays_o, rays_d = pinhole_camera_rays(u, v, fx, fy, image_width, image_height, self.ray_jitter)
            pixel_coords = create_pixel_coords(image_width, image_height)
            worker_intrinsics[cache_key] = (
                cam_params.to_dict(),
                torch.tensor(rays_o, dtype=torch.float32).reshape(out_shape),
                torch.tensor(rays_d, dtype=torch.float32).reshape(out_shape),
                type(cam_params).__name__,
                pixel_coords,
            )

        camera_params, rays_o_cpu, rays_d_cpu, camera_name, pixel_coords_cpu = worker_intrinsics[cache_key]
        rays_o = rays_o_cpu.to(self.device, non_blocking=True)
        rays_d = rays_d_cpu.to(self.device, non_blocking=True)
        pixel_coords = pixel_coords_cpu.to(self.device, non_blocking=True)
        sample = {
            "rgb_gt": data.unsqueeze(0),
            "rays_ori": rays_o,
            "rays_dir": rays_d,
            "T_to_world": pose.unsqueeze(0),
            f"intrinsics_{camera_name}": camera_params,
            "camera_idx": camera_idx,
            "frame_idx": frame_idx,
            "frame_time": frame_time,
            "pixel_coords": pixel_coords,
        }
        return Batch(**sample)

    def create_dataset_camera_visualization(self):
        cameras = self.dataparser_outputs.cameras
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

            image_data = np.asarray(Image.open(self.dataparser_outputs.image_filenames[i_cam]).convert("RGB"))
            h, w = image_data.shape[:2]
            f_w = float(cameras.fx[i_cam].item()) / self.downsample_factor
            f_h = float(cameras.fy[i_cam].item()) / self.downsample_factor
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
