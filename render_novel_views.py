#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision

from threedgrut.datasets.camera_models import (
    OpenCVFisheyeCameraModelParameters,
    OpenCVPinholeCameraModelParameters,
    ShutterType,
    image_points_to_camera_rays,
    pixels_to_image_points,
)
from threedgrut.datasets.protocols import Batch
from threedgrut.datasets.utils import create_pixel_coords, pinhole_camera_rays
from threedgrut.model.model import MixtureOfGaussians
from threedgrut.utils.logger import logger


def _as_np_array(x: Any, dtype: np.dtype) -> np.ndarray:
    return np.asarray(x, dtype=dtype)


def _build_fisheye_batch(
    view: dict[str, Any],
    intrinsics: dict[str, Any],
    device: str,
    view_idx: int,
) -> Batch:
    w, h = intrinsics["resolution"]
    resolution = _as_np_array([w, h], np.int64)
    principal_point = _as_np_array(intrinsics["principal_point"], np.float32)
    focal_length = _as_np_array(intrinsics["focal_length"], np.float32)
    radial_coeffs = _as_np_array(intrinsics["radial_coeffs"], np.float32)
    max_angle = float(intrinsics["max_angle"])

    params = OpenCVFisheyeCameraModelParameters(
        resolution=resolution,
        shutter_type=ShutterType.GLOBAL,
        principal_point=principal_point,
        focal_length=focal_length,
        radial_coeffs=radial_coeffs,
        max_angle=max_angle,
    )

    u = np.tile(np.arange(w), h)
    v = np.arange(h).repeat(w)
    int_pixel_coords = torch.tensor(np.stack([u, v], axis=1), dtype=torch.int32, device=device)
    image_points = pixels_to_image_points(int_pixel_coords)
    rays_d_cam = image_points_to_camera_rays(params, image_points, device=device).to(torch.float32).reshape(1, h, w, 3)
    rays_o_cam = torch.zeros_like(rays_d_cam, dtype=torch.float32)

    c2w = torch.tensor(np.asarray(view["c2w"], dtype=np.float32), dtype=torch.float32, device=device).reshape(1, 4, 4)
    pixel_coords = create_pixel_coords(w, h, device=torch.device(device))

    return Batch(
        rays_ori=rays_o_cam,
        rays_dir=rays_d_cam,
        T_to_world=c2w,
        intrinsics_OpenCVFisheyeCameraModelParameters=params.to_dict(),
        camera_idx=int(view.get("camera_idx", 0)),
        frame_idx=int(view.get("frame_idx", view_idx)),
        pixel_coords=pixel_coords,
    )


def _build_pinhole_batch(
    view: dict[str, Any],
    intrinsics: dict[str, Any],
    device: str,
    view_idx: int,
) -> Batch:
    w, h = intrinsics["resolution"]
    resolution = _as_np_array([w, h], np.int64)
    principal_point = _as_np_array(intrinsics["principal_point"], np.float32)
    focal_length = _as_np_array(intrinsics["focal_length"], np.float32)
    radial_coeffs = _as_np_array(intrinsics.get("radial_coeffs", [0, 0, 0, 0, 0, 0]), np.float32)
    tangential_coeffs = _as_np_array(intrinsics.get("tangential_coeffs", [0, 0]), np.float32)
    thin_prism_coeffs = _as_np_array(intrinsics.get("thin_prism_coeffs", [0, 0, 0, 0]), np.float32)

    params = OpenCVPinholeCameraModelParameters(
        resolution=resolution,
        shutter_type=ShutterType.GLOBAL,
        principal_point=principal_point,
        focal_length=focal_length,
        radial_coeffs=radial_coeffs,
        tangential_coeffs=tangential_coeffs,
        thin_prism_coeffs=thin_prism_coeffs,
    )

    u = np.tile(np.arange(w), h)
    v = np.arange(h).repeat(w)
    rays_o_np, rays_d_np = pinhole_camera_rays(
        x=u,
        y=v,
        f_x=float(focal_length[0]),
        f_y=float(focal_length[1]),
        w=int(w),
        h=int(h),
        ray_jitter=None,
    )
    rays_o_cam = torch.tensor(rays_o_np, dtype=torch.float32, device=device).reshape(1, h, w, 3)
    rays_d_cam = torch.tensor(rays_d_np, dtype=torch.float32, device=device).reshape(1, h, w, 3)

    c2w = torch.tensor(np.asarray(view["c2w"], dtype=np.float32), dtype=torch.float32, device=device).reshape(1, 4, 4)
    pixel_coords = create_pixel_coords(w, h, device=torch.device(device))

    return Batch(
        rays_ori=rays_o_cam,
        rays_dir=rays_d_cam,
        T_to_world=c2w,
        intrinsics_OpenCVPinholeCameraModelParameters=params.to_dict(),
        camera_idx=int(view.get("camera_idx", 0)),
        frame_idx=int(view.get("frame_idx", view_idx)),
        pixel_coords=pixel_coords,
    )


def _build_batch(view: dict[str, Any], default_intrinsics: dict[str, Any], device: str, view_idx: int) -> Batch:
    intrinsics = dict(default_intrinsics)
    intrinsics.update(view.get("intrinsics", {}))
    camera_model = str(intrinsics.get("camera_model", "opencv_fisheye")).lower()

    if "resolution" not in intrinsics:
        raise ValueError("Missing intrinsics.resolution. Expected [width, height].")
    if "focal_length" not in intrinsics:
        raise ValueError("Missing intrinsics.focal_length. Expected [fx, fy].")
    if "principal_point" not in intrinsics:
        raise ValueError("Missing intrinsics.principal_point. Expected [cx, cy].")
    if "c2w" not in view:
        raise ValueError("Missing view.c2w. Expected a 4x4 camera-to-world matrix.")

    if camera_model in {"opencv_fisheye", "fisheye"}:
        if "radial_coeffs" not in intrinsics:
            raise ValueError("Fisheye intrinsics require radial_coeffs [k1,k2,k3,k4].")
        if "max_angle" not in intrinsics:
            raise ValueError("Fisheye intrinsics require max_angle in radians.")
        return _build_fisheye_batch(view, intrinsics, device, view_idx)

    if camera_model in {"opencv_pinhole", "pinhole"}:
        return _build_pinhole_batch(view, intrinsics, device, view_idx)

    raise ValueError(f"Unsupported camera_model: {camera_model}")


def _load_model(checkpoint_path: str, device: str) -> MixtureOfGaussians:
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    conf = checkpoint["config"]
    conf.render.enable_kernel_timings = True

    model = MixtureOfGaussians(conf)
    model.init_from_checkpoint(checkpoint, setup_optimizer=False)
    model = model.to(device)
    model.build_acc()
    model.eval()
    return model


def _read_novel_views(path: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    default_intrinsics = payload.get("intrinsics", {})
    views = payload.get("views", [])
    if not views:
        raise ValueError("novel_views.json must contain a non-empty `views` list.")
    return default_intrinsics, views


def _default_output_name(view_idx: int) -> str:
    return f"{view_idx:05d}.png"


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Render novel views from explicit camera poses/intrinsics.")
    parser.add_argument("--checkpoint", required=True, type=str, help="Path to a trained checkpoint.")
    parser.add_argument(
        "--novel-views-json",
        required=True,
        type=str,
        help="JSON file containing target camera parameters and poses.",
    )
    parser.add_argument("--out-dir", required=True, type=str, help="Output directory for rendered images.")
    parser.add_argument("--device", default="cuda", type=str, help="Torch device. Default: cuda.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    logger.info("Loading model from checkpoint...")
    model = _load_model(args.checkpoint, args.device)
    default_intrinsics, views = _read_novel_views(args.novel_views_json)

    logger.info(f"Rendering {len(views)} novel views...")
    for idx, view in enumerate(views):
        batch = _build_batch(view, default_intrinsics, args.device, idx)
        outputs = model(batch, train=False)
        pred_rgb = outputs["pred_rgb"].squeeze(0).permute(2, 0, 1).clamp(0.0, 1.0).cpu()

        output_name = str(view.get("output", _default_output_name(idx)))
        output_path = Path(args.out_dir) / output_name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torchvision.utils.save_image(pred_rgb, str(output_path))

        logger.info(f"[{idx+1}/{len(views)}] Saved: {output_path}")

    logger.info(f"Done. Outputs written to: {args.out_dir}")


if __name__ == "__main__":
    main()
