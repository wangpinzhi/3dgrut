# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import gzip
import os
from pathlib import Path
from typing import Any, Optional, Tuple

import msgpack
import numpy as np
import torch
from plyfile import PlyData, PlyElement

import threedgrt_tracer
import threedgrut.model.background as background
import threedgut_tracer
from threedgrut.datasets.protocols import Batch
from threedgrut.datasets.utils import read_colmap_points3D_text, read_next_bytes
from threedgrut.export.base import ExportableModel
from threedgrut.export.ingp_exporter import INGPExporter
from threedgrut.export.ply_exporter import PLYExporter
from threedgrut.model.geometry import k_nearest_neighbors, nearest_neighbor_dist_cpuKD
from threedgrut.optimizers import SelectiveAdam
from threedgrut.utils.logger import logger
from threedgrut.utils.misc import (
    get_activation_function,
    get_scheduler,
    quaternion_to_so3,
    sh_degree_to_num_features,
    sh_degree_to_specular_dim,
    to_np,
    to_torch,
)
from threedgrut.utils.render import RGB2SH

from nerfstudio.model_components.dynamic_actors import DynamicActors, DynamicActorsConfig
from nerfstudio.utils.poses import inverse as pose_inverse
from nerfstudio.data.utils.data_utils import points_in_box
from nerfstudio.cameras.lidars import transform_points
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.cameras.lidars import transform_points_pairwise


class MixtureOfGaussians(torch.nn.Module, ExportableModel):
    """ """

    @property
    def num_gaussians(self):
        return self.positions.shape[0]

    def feature_fields(self) -> list[str]:
        """Returns a list of feature field names - subclasses can override"""
        return [
            "features_albedo",
            "features_specular",
        ]

    def get_positions(self) -> torch.Tensor:
        return self.positions

    def get_max_n_features(self) -> int:
        return self.max_n_features

    def get_n_active_features(self) -> int:
        return self.n_active_features

    def get_features_albedo(self) -> torch.Tensor:
        return self.features_albedo

    def get_features_specular(self) -> torch.Tensor:
        return self.features_specular

    def get_features(self):
        return torch.cat((self.features_albedo, self.features_specular), dim=1)

    def get_scale(self, preactivation=False):
        if preactivation:
            return self.scale
        else:
            return self.scale_activation(self.scale)

    def get_rotation(self, preactivation=False):
        if preactivation:
            return self.rotation
        else:
            return self.rotation_activation(self.rotation)

    def get_density(self, preactivation=False):
        if preactivation:
            return self.density
        else:
            return self.density_activation(self.density)

    def get_covariance(self) -> torch.Tensor:
        scales = self.get_scale()

        S = torch.zeros((self.num_gaussians, 3, 3), dtype=scales.dtype, device=self.device)
        R = quaternion_to_so3(self.get_rotation())

        S[:, 0, 0] = scales[:, 0]
        S[:, 1, 1] = scales[:, 1]
        S[:, 2, 2] = scales[:, 2]

        return R @ S @ S.transpose(1, 2) @ R.transpose(1, 2)

    def get_model_parameters(self) -> dict:
        assert self.optimizer is not None, "Optimizer need to be initialized when storing the checkpoint"

        model_params = {
            "positions": self.positions,
            "rotation": self.rotation,
            "scale": self.scale,
            "density": self.density,
            "gaussian_ids": self.gaussian_ids,
            "background": self.background.state_dict(),
            # Add other attributes that we need at restore
            "n_active_features": self.n_active_features,
            "max_n_features": self.max_n_features,
            "progressive_training": self.progressive_training,
            "scene_extent": self.scene_extent,
            # Add optimizer state dict
            "optimizer": self.optimizer.state_dict(),
            "config": self.conf,
        }

        if self.progressive_training:
            model_params["feature_dim_increase_interval"] = self.feature_dim_increase_interval
            model_params["feature_dim_increase_step"] = self.feature_dim_increase_step

        if self.feature_type == "sh":
            model_params["features_albedo"] = self.features_albedo
            model_params["features_specular"] = self.features_specular
        if self.dynamic_actors is not None:
            model_params["dynamic_actors"] = self.dynamic_actors.state_dict()

        return model_params

    def __init__(self, conf, scene_extent=None):
        super().__init__()

        sh_degree = conf.model.progressive_training.max_n_features
        render_sph_degree = conf.render.particle_radiance_sph_degree
        if sh_degree > render_sph_degree:
            logger.warning(
                f"model.progressive_training.max_n_features ({sh_degree}) is greater than "
                f"render.particle_radiance_sph_degree ({render_sph_degree}). "
                f"Clamping max_n_features to {render_sph_degree}."
            )
            sh_degree = render_sph_degree
        specular_dim = sh_degree_to_specular_dim(sh_degree)
        self.positions = torch.nn.Parameter(
            torch.empty([0, 3])
        )  # Positions of the 3D Gaussians (x, y, z) [n_gaussians, 3]
        self.rotation = torch.nn.Parameter(
            torch.empty([0, 4])
        )  # Rotation of each Gaussian represented as a unit quaternion [n_gaussians, 4]
        self.scale = torch.nn.Parameter(torch.empty([0, 3]))  # Anisotropic scale of each Gaussian [n_gaussians, 3]
        self.density = torch.nn.Parameter(torch.empty([0, 1]))  # Density of each Gaussian [n_gaussians, 1]
        self.features_albedo = torch.nn.Parameter(
            torch.empty([0, 3])
        )  # Feature vector of the 0th order SH coefficients [n_gaussians, 3] (We split it into two due to different learning rates)
        self.features_specular = torch.nn.Parameter(
            torch.empty([0, specular_dim])
        )  # Features of the higher order SH coefficients [n_gaussians, specular_dim]
        self.max_sh_degree = sh_degree

        self.conf = conf
        self.scene_extent = scene_extent
        self.positions_gradient_norm = None

        self.device = "cuda"
        self.optimizer = None
        self.density_activation = get_activation_function(self.conf.model.density_activation)
        self.density_activation_inv = get_activation_function(self.conf.model.density_activation, inverse=True)
        self.scale_activation = get_activation_function(self.conf.model.scale_activation)
        self.scale_activation_inv = get_activation_function(self.conf.model.scale_activation, inverse=True)
        self.rotation_activation = get_activation_function("normalize")  # The default value of the dim parameter is 1

        self.background = background.make(self.conf.model.background.name, self.conf.model.background)
        self.dynamic_actors: Optional[DynamicActors] = None

        # Gaussian ownership: [0..n_actors-1] dynamic actors, n_actors means static background.
        self.gaussian_ids: Optional[torch.Tensor] = None

        # Check if we would like to do progressive training
        self.feature_type = self.conf.model.progressive_training.feature_type
        self.n_active_features = min(self.conf.model.progressive_training.init_n_features, sh_degree)
        self.max_n_features = (
            sh_degree  # For SH, this is the SH degree (clamped if > render.particle_radiance_sph_degree)
        )
        self.progressive_training = False
        if self.n_active_features < self.max_n_features:
            self.feature_dim_increase_interval = self.conf.model.progressive_training.increase_frequency
            self.feature_dim_increase_step = self.conf.model.progressive_training.increase_step
            self.progressive_training = True

        # Rendering method
        if conf.render.method == "3dgrt":
            self.renderer = threedgrt_tracer.Tracer(conf)
        elif conf.render.method == "3dgut":
            self.renderer = threedgut_tracer.Tracer(conf)
        else:
            raise ValueError(f"Unknown rendering method: {conf.render.method}")

        # State of gradients of Gaussian parameters
        self._gaussians_frozen = False

    @torch.no_grad()
    def build_acc(self, rebuild=True):
        self.renderer.build_acc(self, rebuild)

    def freeze_gaussians(self) -> None:
        """Freeze all Gaussian parameters for PPISP controller distillation.

        This prevents Gaussians from being updated by any loss (including regularization)
        while the controller learns to predict per-frame corrections.
        """
        if self._gaussians_frozen:
            return

        self.positions.requires_grad = False
        self.rotation.requires_grad = False
        self.scale.requires_grad = False
        self.density.requires_grad = False
        self.features_albedo.requires_grad = False
        self.features_specular.requires_grad = False

        self._gaussians_frozen = True
        logger.info("❄️ [Distillation] Gaussian parameters frozen")

    def validate_fields(self):
        num_gaussians = self.num_gaussians
        assert self.positions.shape == (num_gaussians, 3)
        assert self.density.shape == (num_gaussians, 1)
        assert self.rotation.shape == (num_gaussians, 4)
        assert self.scale.shape == (num_gaussians, 3)

        if self.feature_type == "sh":
            assert self.features_albedo.shape == (num_gaussians, 3)
            specular_sh_dims = sh_degree_to_specular_dim(self.max_n_features)
            assert self.features_specular.shape == (num_gaussians, specular_sh_dims)
        else:
            raise ValueError("Neural features not yet supported.")

    def init_from_colmap(self, root_path: str, observer_pts):
        # Special case for scannetpp dataset
        if self.conf.dataset.type == "scannetpp":
            points_file = os.path.join(root_path, "colmap", "points3D.txt")
            pts, rgb, _ = read_colmap_points3D_text(points_file)
            file_pts = torch.tensor(pts, dtype=torch.float32, device=self.device)
            file_rgb = torch.tensor(rgb, dtype=torch.uint8, device=self.device)

        else:
            points_file = os.path.join(root_path, "sparse/0", "points3D.bin")
            # also handle nonbinary points files
            if not os.path.isfile(points_file):
                points_file = os.path.join(root_path, "sparse/0", "points3D.txt")
                pts, rgb, _ = read_colmap_points3D_text(points_file)
                file_pts = torch.tensor(pts, dtype=torch.float32, device=self.device)
                file_rgb = torch.tensor(rgb, dtype=torch.uint8, device=self.device)
            else:

                with open(points_file, "rb") as file:
                    n_pts = read_next_bytes(file, 8, "Q")[0]
                    logger.info(f"Found {n_pts} colmap points")

                    file_pts = np.zeros((n_pts, 3), dtype=np.float32)
                    file_rgb = np.zeros((n_pts, 3), dtype=np.float32)

                    for i_pt in range(n_pts):
                        # read the points
                        pt_data = read_next_bytes(file, 43, "QdddBBBd")
                        file_pts[i_pt, :] = np.array(pt_data[1:4])
                        file_rgb[i_pt, :] = np.array(pt_data[4:7])
                        # NOTE: error stored in last element of file, currently not used

                        # skip the track data
                        t_len = read_next_bytes(file, num_bytes=8, format_char_sequence="Q")[0]
                        read_next_bytes(file, num_bytes=8 * t_len, format_char_sequence="ii" * t_len)

                file_pts = torch.tensor(file_pts, dtype=torch.float32, device=self.device)
                file_rgb = torch.tensor(file_rgb, dtype=torch.uint8, device=self.device)

        assert file_rgb.dtype == torch.uint8, "Expecting RGB values to be in [0, 255] range"
        self.default_initialize_from_points(
            file_pts, observer_pts, file_rgb, use_observer_pts=self.conf.initialization.use_observation_points
        )

    def init_from_fused_point_cloud(self, pc_path: str, observer_pts):
        """
        Initialize gaussians from an fused point cloud PLY file.
        Similar to init_from_colmap but loads from a given PLY file instead of sparse/0/points3D.txt

        Args:
            pc_path: Path to the PLY point cloud file
            observer_pts: Observer points tensor for scale initialization
        """
        logger.info(f"Loading fused point cloud from {pc_path}...")

        # Read PLY file
        plydata = PlyData.read(pc_path)
        vertices = plydata["vertex"]

        # Extract XYZ coordinates
        xyz = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1).astype(np.float32)

        # Extract RGB colors (check if they exist)
        if "red" in vertices and "green" in vertices and "blue" in vertices:
            rgb = np.stack([vertices["red"], vertices["green"], vertices["blue"]], axis=1).astype(np.uint8)
        else:
            # If no colors, initialize with random colors
            logger.warning("No RGB data found in point cloud, using random colors")
            rgb = np.random.randint(0, 256, size=(len(vertices), 3), dtype=np.uint8)

        # Convert to torch tensors
        file_pts = torch.tensor(xyz, dtype=torch.float32, device=self.device)
        file_rgb = torch.tensor(rgb, dtype=torch.uint8, device=self.device)

        logger.info(f"Loaded {len(file_pts)} points from accumulated point cloud")

        # Initialize using the same method as COLMAP
        assert file_rgb.dtype == torch.uint8, "Expecting RGB values to be in [0, 255] range"
        self.default_initialize_from_points(
            file_pts, observer_pts, file_rgb, use_observer_pts=self.conf.initialization.use_observation_points
        )

    def init_from_pretrained_point_cloud(self, pc_path: str, set_optimizable_parameters: bool = True):
        data = PlyData.read(pc_path)
        num_gaussians = len(data["vertex"])
        self.positions = torch.nn.Parameter(
            to_torch(
                np.transpose(
                    np.stack((data["vertex"]["x"], data["vertex"]["y"], data["vertex"]["z"]), dtype=np.float32)
                ),
                device=self.device,
            )
        )  # type: ignore
        self.rotation = torch.nn.Parameter(
            to_torch(
                np.transpose(
                    np.stack(
                        (
                            data["vertex"]["rot_0"],
                            data["vertex"]["rot_1"],
                            data["vertex"]["rot_2"],
                            data["vertex"]["rot_3"],
                        ),
                        dtype=np.float32,
                    )
                ),
                device=self.device,
            )
        )  # type: ignore
        self.scale = torch.nn.Parameter(
            to_torch(
                np.transpose(
                    np.stack(
                        (data["vertex"]["scale_0"], data["vertex"]["scale_1"], data["vertex"]["scale_2"]),
                        dtype=np.float32,
                    )
                ),
                device=self.device,
            )
        )  # type: ignore
        self.density = torch.nn.Parameter(
            to_torch(data["vertex"]["opacity"].astype(np.float32).reshape(num_gaussians, 1), device=self.device)
        )
        self.features_albedo = torch.nn.Parameter(
            to_torch(
                np.transpose(
                    np.stack(
                        (data["vertex"]["f_dc_0"], data["vertex"]["f_dc_1"], data["vertex"]["f_dc_2"]), dtype=np.float32
                    )
                ),
                device=self.device,
            )
        )  # type: ignore

        feats_sph = to_torch(
            np.transpose(
                np.stack(
                    (
                        data["vertex"]["f_rest_0"],
                        data["vertex"]["f_rest_1"],
                        data["vertex"]["f_rest_2"],
                        data["vertex"]["f_rest_3"],
                        data["vertex"]["f_rest_4"],
                        data["vertex"]["f_rest_5"],
                        data["vertex"]["f_rest_6"],
                        data["vertex"]["f_rest_7"],
                        data["vertex"]["f_rest_8"],
                        data["vertex"]["f_rest_9"],
                        data["vertex"]["f_rest_10"],
                        data["vertex"]["f_rest_11"],
                        data["vertex"]["f_rest_12"],
                        data["vertex"]["f_rest_13"],
                        data["vertex"]["f_rest_14"],
                        data["vertex"]["f_rest_15"],
                        data["vertex"]["f_rest_16"],
                        data["vertex"]["f_rest_17"],
                        data["vertex"]["f_rest_18"],
                        data["vertex"]["f_rest_19"],
                        data["vertex"]["f_rest_20"],
                        data["vertex"]["f_rest_21"],
                        data["vertex"]["f_rest_22"],
                        data["vertex"]["f_rest_23"],
                        data["vertex"]["f_rest_24"],
                        data["vertex"]["f_rest_25"],
                        data["vertex"]["f_rest_26"],
                        data["vertex"]["f_rest_27"],
                        data["vertex"]["f_rest_28"],
                        data["vertex"]["f_rest_29"],
                        data["vertex"]["f_rest_30"],
                        data["vertex"]["f_rest_31"],
                        data["vertex"]["f_rest_32"],
                        data["vertex"]["f_rest_33"],
                        data["vertex"]["f_rest_34"],
                        data["vertex"]["f_rest_35"],
                        data["vertex"]["f_rest_36"],
                        data["vertex"]["f_rest_37"],
                        data["vertex"]["f_rest_38"],
                        data["vertex"]["f_rest_39"],
                        data["vertex"]["f_rest_40"],
                        data["vertex"]["f_rest_41"],
                        data["vertex"]["f_rest_42"],
                        data["vertex"]["f_rest_43"],
                        data["vertex"]["f_rest_44"],
                    ),
                    dtype=np.float32,
                )
            ),
            device=self.device,
        )

        # reinterpret from C-style to F-style layout
        feats_sph = feats_sph.reshape(num_gaussians, 3, -1).transpose(-1, -2).reshape(num_gaussians, -1)

        self.features_specular = torch.nn.Parameter(feats_sph)

        if set_optimizable_parameters:
            self.set_optimizable_parameters()
        self.validate_fields()

    @torch.no_grad()
    def init_from_random_point_cloud(
        self,
        num_gaussians: int = 100_000,
        dtype=torch.float32,
        set_optimizable_parameters: bool = True,
        xyz_max=1.5,
        xyz_min=-1.5,
    ):

        logger.info(f"Generating random point cloud ({num_gaussians})...")

        # We create random points inside the bounds of the synthetic Blender scenes
        # xyz in [-1.5, 1.5] -> standard NeRF convention, people often scale with 0.33 to get it to [-0.5, 0.5]
        fused_point_cloud = (
            torch.rand((num_gaussians, 3), dtype=dtype, device=self.device) * (xyz_max - xyz_min) + xyz_min
        )
        # sh albedo in [0, 0.0039]
        fused_color = torch.rand((num_gaussians, 3), dtype=dtype, device=self.device) / 255.0

        features_albedo = features_specular = None
        if self.feature_type == "sh":
            features_albedo = fused_color.contiguous()
            max_sh_degree = self.max_n_features
            num_specular_features = sh_degree_to_specular_dim(max_sh_degree)
            features_specular = torch.zeros(
                (num_gaussians, num_specular_features), dtype=dtype, device=self.device
            ).contiguous()

        dist = torch.clamp_min(nearest_neighbor_dist_cpuKD(fused_point_cloud), 1e-3)
        scales = torch.log(dist * self.conf.model.default_scale_factor)[..., None].repeat(1, 3)

        rots = torch.rand((num_gaussians, 4), device=self.device)
        rots[:, 0] = 1

        opacities = self.density_activation_inv(
            self.conf.model.default_density * torch.ones((num_gaussians, 1), dtype=dtype, device=self.device)
        )

        self.positions = torch.nn.Parameter(fused_point_cloud)  # type: ignore
        self.rotation = torch.nn.Parameter(rots.to(dtype=dtype, device=self.device))
        self.scale = torch.nn.Parameter(scales.to(dtype=dtype, device=self.device))
        self.density = torch.nn.Parameter(opacities.to(dtype=dtype, device=self.device))
        self.features_albedo = torch.nn.Parameter(features_albedo.to(dtype=dtype, device=self.device))
        self.features_specular = torch.nn.Parameter(features_specular.to(dtype=dtype, device=self.device))

        if set_optimizable_parameters:
            self.set_optimizable_parameters()
        self.validate_fields()

    def init_from_checkpoint(
        self,
        checkpoint: dict,
        setup_optimizer: bool = True,
        trajectories: Optional[list[dict[str, Any]]] = None,
    ):
        self.positions = checkpoint["positions"]
        self.rotation = checkpoint["rotation"]
        self.scale = checkpoint["scale"]
        self.density = checkpoint["density"]
        self.features_albedo = checkpoint["features_albedo"]
        self.features_specular = checkpoint["features_specular"]
        self.n_active_features = checkpoint["n_active_features"]
        self.max_n_features = checkpoint["max_n_features"]
        self.scene_extent = checkpoint["scene_extent"]
        if checkpoint.get("gaussian_ids", None) is not None:
            self._set_gaussian_ids_buffer(checkpoint["gaussian_ids"])

        if self.progressive_training:
            self.feature_dim_increase_interval = checkpoint["feature_dim_increase_interval"]
            self.feature_dim_increase_step = checkpoint["feature_dim_increase_step"]

        dynamic_actors_state = checkpoint.get("dynamic_actors", None)
        if dynamic_actors_state is not None:
            if trajectories is None:
                logger.warning(
                    "Checkpoint contains dynamic_actors but no trajectories were provided. "
                    "Skipping dynamic_actors restore."
                )
                self.dynamic_actors = None
            else:
                self.dynamic_actors = DynamicActors(DynamicActorsConfig(), trajectories).to(self.device)
                self.dynamic_actors.load_state_dict(dynamic_actors_state)
        else:
            self.dynamic_actors = None

        self.background.load_state_dict(checkpoint["background"])
        if setup_optimizer:
            self.set_optimizable_parameters()
            self.setup_optimizer(state_dict=checkpoint["optimizer"])
        self.validate_fields()

    def default_initialize_from_points(self, pts, observer_pts, colors=None, use_observer_pts=True):
        """
        Given an Nx3 array of points (and optionally Nx3 rgb colors),
        initialize default values for the other parameters of the model
        """

        dtype = torch.float32

        N = pts.shape[0]
        positions = pts

        # Random rotations
        rots = torch.rand((N, 4), dtype=dtype, device=self.device)

        if use_observer_pts:
            # NOTE: it seems we get different scales compared to the original 3DGS implementation
            # estimate scales based on distances to observers
            dist_to_observers = torch.clamp_min(nearest_neighbor_dist_cpuKD(pts, observer_pts), 1e-7)
            observation_scale = dist_to_observers * self.conf.initialization.observation_scale_factor
        else:
            # Initialize the GS size to be the average dist of the 3 nearest neighbors
            dist2_avg = (k_nearest_neighbors(pts, 4)[:, 1:] ** 2).mean(dim=-1)  # [N,]
            observation_scale = torch.sqrt(dist2_avg)

        observation_scale = observation_scale * self.conf.model.default_scale_factor

        scales = self.scale_activation_inv(observation_scale)[:, None].repeat(1, 3)

        # set density as a constant
        opacities = self.density_activation_inv(
            torch.full((N, 1), fill_value=self.conf.model.default_density, dtype=dtype, device=self.device)
        )

        # set colors, random if they weren't given
        if colors is None:
            colors = torch.randint(0, 256, (N, 3), dtype=torch.uint8, device=self.device)

        features_albedo = to_torch(RGB2SH(to_np(colors.float() / 255.0)), device=self.device)

        num_specular_dims = sh_degree_to_specular_dim(self.max_n_features)
        features_specular = torch.zeros((N, num_specular_dims))

        self.positions = torch.nn.Parameter(positions.to(dtype=dtype, device=self.device))
        self.rotation = torch.nn.Parameter(rots.to(dtype=dtype, device=self.device))
        self.scale = torch.nn.Parameter(scales.to(dtype=dtype, device=self.device))
        self.density = torch.nn.Parameter(opacities.to(dtype=dtype, device=self.device))
        self.features_albedo = torch.nn.Parameter(features_albedo.to(dtype=dtype, device=self.device))
        self.features_specular = torch.nn.Parameter(features_specular.to(dtype=dtype, device=self.device))

        self.set_optimizable_parameters()
        self.validate_fields()

    def setup_optimizer(self, state_dict=None):
        params = []
        for name, args in self.conf.optimizer.params.items():
            module = getattr(self, name, None)

            # If the module is a torch.nn.Module, we can add all of its trainable parameters to the optimizer
            if isinstance(module, torch.nn.Module):
                module_parameters = filter(lambda p: p.requires_grad and len(p) > 0, module.parameters())
                n_params = sum([np.prod(p.size(), dtype=int) for p in module_parameters])

                if n_params > 0:
                    params.append({"params": module.parameters(), "name": name, **args})

            # If the module is a torch.nn.Parameter, we can add it to the optimizer
            elif isinstance(module, torch.nn.Parameter):
                if module.requires_grad:
                    params.append({"params": [module], "name": name, **args})

        if self.conf.optimizer.type == "adam":
            self.optimizer = torch.optim.Adam(params, lr=self.conf.optimizer.lr, eps=self.conf.optimizer.eps)
            logger.info("🔆 Using Adam optimizer")
        elif self.conf.optimizer.type == "selective_adam":
            self.optimizer = SelectiveAdam(params, lr=self.conf.optimizer.lr, eps=self.conf.optimizer.eps)
            logger.info("🔆 Using Selective Adam optimizer")
        else:
            raise ValueError(f"Unknown optimizer type: {self.conf.optimizer.type}")

        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "positions":
                param_group["lr"] *= self.scene_extent  # Multiply the position lr by the scene scale

        self.setup_scheduler()

        # When loading from the checkpoint also load the state dict
        if state_dict is not None:
            self.optimizer.load_state_dict(state_dict)

    def setup_scheduler(self):
        self.schedulers = {}
        for name, args in self.conf.scheduler.items():
            module = getattr(self, name, None)
            if module is None or args.type is None:
                continue
            if isinstance(module, torch.nn.Parameter):
                is_trainable = module.requires_grad
            elif isinstance(module, torch.nn.Module):
                is_trainable = any(p.requires_grad for p in module.parameters())
            else:
                is_trainable = False
            if is_trainable:
                if name == "positions":
                    self.schedulers[name] = get_scheduler(args.type)(
                        lr_init=args.lr_init * self.scene_extent,
                        lr_final=args.lr_final * self.scene_extent,
                        max_steps=args.max_steps,
                    )
                else:
                    self.schedulers[name] = get_scheduler(args.type)(**args)

    def scheduler_step(self, step):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] in self.schedulers:
                lr = self.schedulers[param_group["name"]](step)
                if lr is not None:
                    param_group["lr"] = lr

    def _set_gaussian_ids_buffer(self, values: torch.Tensor) -> None:
        values = values.to(device=self.device, dtype=torch.long)
        if hasattr(self, "gaussian_ids"):
            if "gaussian_ids" in self._buffers:
                del self._buffers["gaussian_ids"]
            else:
                delattr(self, "gaussian_ids")
        self.register_buffer("gaussian_ids", values)

    def prune_seed_points(self, seed_points: torch.Tensor, is_dynamic: bool = False):
        """Prune the seed points to the maximum number of seed points allowed.

        seed_points - Seed points tensor of shape (N, 6).

        Returns:
            Pruned seed points tensor.
        """
        max_num_seed_points: int = 2_000_000
        if seed_points is None or seed_points.shape[0] == 0:
            return seed_points

        if max_num_seed_points > 0 and seed_points.shape[0] > max_num_seed_points:
            n_seed_points = seed_points.shape[0]
            perm_idx = torch.randperm(n_seed_points)
            seed_points = seed_points[perm_idx][: max_num_seed_points]
        return seed_points


    @torch.no_grad()
    def split_seed_points(self, seed_points: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
        """Split the seed points into static and dynamic points using the dynamic actors information.

        seed_points - Tuple of (points, colors, times)

        Returns:
            Tuple of (static_points, dynamic_points). Points have shape (N, 6) where N is the number of points and the
            columns are x, y, z, r, g, b. Dynamic points is a list of tensors, one for each actor.
        """
        min_points_per_actor: int = 500
        num_actors = self.dynamic_actors.n_actors
        static_points = []
        dynamic_points = [[] for _ in range(num_actors)]
        unique_seed_point_times = seed_points[2].unique()
        # begin by adding a few random points to all actors
        for actor_idx in range(num_actors):
            n_points: int = min_points_per_actor
            random_points = (
                torch.rand((n_points, 3), device=seed_points[0].device) - 0.5
            ) * self.dynamic_actors.actor_sizes[actor_idx]
            random_colors = torch.rand((n_points, 3), device=seed_points[0].device) * 255
            dynamic_points[actor_idx].append(torch.cat([random_points, random_colors], dim=-1))
        for current_time in unique_seed_point_times:
            points = seed_points[0][seed_points[2] == current_time]
            colors = seed_points[1][seed_points[2] == current_time]
            static_mask = torch.ones(points.shape[0], dtype=torch.bool, device=points.device)
            boxes2world, exists_at_time = self.dynamic_actors.get_boxes2world(current_time.unsqueeze(-1), flatten=False)
            boxes2world = boxes2world.squeeze(0)
            exists_at_time = exists_at_time.squeeze(0)
            assert boxes2world.shape[0] == num_actors
            for actor_idx in range(num_actors):
                if exists_at_time[actor_idx]:
                    actor_mask = points_in_box(
                        points,
                        boxes2world[actor_idx],
                        self.dynamic_actors.actor_sizes[actor_idx] + self.dynamic_actors.actor_padding,
                    )
                    if actor_mask.any():
                        world2box = pose_inverse(boxes2world[actor_idx]).reshape(-1, 3, 4)
                        points_in_local_box = transform_points(points[actor_mask].reshape(-1, 3), world2box)
                        mirrored_points = points_in_local_box.clone()
                        mirrored_points[:, 0] *= -1
                        points_in_local_box = torch.cat([points_in_local_box, mirrored_points], dim=0)
                        actor_colors = torch.cat([colors[actor_mask], colors[actor_mask]], dim=0)
                        dynamic_points[actor_idx].append(
                            torch.cat([points_in_local_box, actor_colors], dim=-1)
                        )  # x, y, z, r, g, b

                        static_mask = static_mask & ~actor_mask
                    else:
                        dynamic_points[actor_idx].append(torch.empty((0, 6), device=points.device))

            static_points.append(torch.cat([points[static_mask], colors[static_mask]], dim=-1))  # x, y, z, r, g, b

        # TODO(carlinds): Currently pruning per actor and static scene. Total number of points will be more than max_num_seed_points.
        dynamic_points = [self.prune_seed_points(torch.cat(points), is_dynamic=True) for points in dynamic_points]
        static_points = self.prune_seed_points(torch.cat(static_points))
        return static_points, dynamic_points

    def init_from_seed_points_with_split(
        self,
        points_world: torch.Tensor,
        colors: torch.Tensor,
        times: torch.Tensor,
        trajectories: list[dict[str, Any]],
        scene_box: SceneBox,
    ) -> None:
        """Initialize from lidar seed points, splitting static/dynamic using trajectories."""
        n_far_points: float = 300_000

        self.dynamic_actors = DynamicActors(DynamicActorsConfig(), trajectories).to(self.device)

        static_points, dynamic_points = self.split_seed_points((points_world, colors, times))

        scene_width, scene_length = scene_box.aabb.diff(dim=0)[..., 0].item(), scene_box.aabb.diff(dim=0)[..., 1].item()
        random_directions = torch.rand(int(n_far_points), 3, device=self.device) - 0.5
        random_directions[:, -1] = torch.abs(random_directions[:, -1])
        random_directions = random_directions / random_directions.norm(dim=-1, keepdim=True)
        random_distances = torch.rand(int(n_far_points), 1, device=self.device)
        near = min(scene_width, scene_length) / 2
        far = 1e4
        random_distances = 1 / (1 / near * (1 - random_distances) + 1 / far * random_distances)
        far_points = random_directions * random_distances
        far_points = torch.cat([far_points, torch.randint_like(far_points, low=0, high=255)], dim=-1)

        # randomly sample points within the scene box
        close_points = torch.rand(int(n_far_points), 3, device=self.device) - 0.5
        close_points = close_points * torch.tensor([scene_width, scene_length, 50], device=self.device)
        close_points = torch.cat([close_points, torch.randint_like(close_points, low=0, high=255)], dim=-1)

        static_points = torch.cat([static_points, far_points, close_points], dim=0)

        # Mirror dynamic actor points in actor-local x-axis to build a symmetric initialization.
        mirrored_dynamic_points: list[torch.Tensor] = []
        for actor_points in dynamic_points:
            mirrored_actor_points = actor_points.clone()
            mirrored_actor_points[:, 0] *= -1
            mirrored_dynamic_points.append(torch.cat([actor_points, mirrored_actor_points], dim=0))

        dynamic_points = mirrored_dynamic_points
        all_seed_points = dynamic_points + [static_points]
        n_actors = len(dynamic_points)

        positions_list: list[torch.Tensor] = []
        scales_list: list[torch.Tensor] = []
        rotations_list: list[torch.Tensor] = []
        densities_list: list[torch.Tensor] = []
        features_albedo_list: list[torch.Tensor] = []
        features_specular_list: list[torch.Tensor] = []
        gaussian_ids_list: list[torch.Tensor] = []

        num_specular_dims = sh_degree_to_specular_dim(self.max_n_features)
        dtype = torch.float32
        for actor_idx, seed in enumerate(all_seed_points):
            if seed.shape[0] == 0:
                continue

            pts = seed[:, :3].to(dtype=dtype, device=self.device)
            rgb = seed[:, 3:].to(dtype=dtype, device=self.device)
            rgb = torch.clamp(rgb, 0.0, 255.0) / 255.0

            n_points = pts.shape[0]
            rots = torch.rand((n_points, 4), dtype=dtype, device=self.device)

            dist = torch.clamp_min(nearest_neighbor_dist_cpuKD(pts), 1e-7)
            observation_scale = dist * self.conf.model.default_scale_factor
            scales = self.scale_activation_inv(observation_scale)[:, None].repeat(1, 3)

            densities = self.density_activation_inv(
                torch.full((n_points, 1), fill_value=self.conf.model.default_density, dtype=dtype, device=self.device)
            )
            features_albedo = to_torch(RGB2SH(to_np(rgb)), device=self.device).to(dtype=dtype)
            features_specular = torch.zeros((n_points, num_specular_dims), dtype=dtype, device=self.device)

            gaussian_id = actor_idx if actor_idx < n_actors else n_actors
            gaussian_ids = torch.full((n_points,), fill_value=gaussian_id, dtype=torch.long, device=self.device)

            positions_list.append(pts)
            scales_list.append(scales)
            rotations_list.append(rots)
            densities_list.append(densities)
            features_albedo_list.append(features_albedo)
            features_specular_list.append(features_specular)
            gaussian_ids_list.append(gaussian_ids)

        self.positions = torch.nn.Parameter(torch.cat(positions_list, dim=0))
        self.scale = torch.nn.Parameter(torch.cat(scales_list, dim=0))
        self.rotation = torch.nn.Parameter(torch.cat(rotations_list, dim=0))
        self.density = torch.nn.Parameter(torch.cat(densities_list, dim=0))
        self.features_albedo = torch.nn.Parameter(torch.cat(features_albedo_list, dim=0))
        self.features_specular = torch.nn.Parameter(torch.cat(features_specular_list, dim=0))
        self._set_gaussian_ids_buffer(torch.cat(gaussian_ids_list, dim=0))

        self.set_optimizable_parameters()
        self.validate_fields()


    def prune_gaussian_ids(self, valid_mask: torch.Tensor) -> None:
        if self.gaussian_ids is not None:
            self._set_gaussian_ids_buffer(self.gaussian_ids[valid_mask])

    def sync_gaussian_ids_after_densification(self) -> None:
        """Extend gaussian_ids when new Gaussians are appended by strategies."""
        if self.dynamic_actors is None:
            return
        self._ensure_gaussian_ids()
    
    def _ensure_gaussian_ids(self) -> None:
        """Ensure gaussian_ids exists and matches current number of gaussians."""
        if self.dynamic_actors is None:
            return
        n_gaussians = self.num_gaussians
        static_id = self.dynamic_actors.n_actors
        if self.gaussian_ids is None:
            self._set_gaussian_ids_buffer(torch.full((n_gaussians,), static_id, device=self.device))
            return
        if self.gaussian_ids.shape[0] != n_gaussians:
            ids = torch.full((n_gaussians,), static_id, device=self.device, dtype=torch.long)
            keep = min(self.gaussian_ids.shape[0], n_gaussians)
            ids[:keep] = self.gaussian_ids[:keep]
            self._set_gaussian_ids_buffer(ids)

    def set_optimizable_parameters(self):
        self._ensure_gaussian_ids()
        if not self.conf.model.optimize_density:
            self.density.requires_grad = False
        if not self.conf.model.optimize_features_albedo:
            self.features_albedo.requires_grad = False
        if not self.conf.model.optimize_features_specular:
            self.features_specular.requires_grad = False
        if not self.conf.model.optimize_rotation:
            self.rotation.requires_grad = False
        if not self.conf.model.optimize_scale:
            self.scale.requires_grad = False
        if not self.conf.model.optimize_position:
            self.positions.requires_grad = False

    def update_optimizable_parameters(self, optimizable_tensors: dict[str, torch.Tensor]):
        for name, value in optimizable_tensors.items():
            setattr(self, name, value)

    def increase_num_active_features(self) -> None:
        self.n_active_features = min(self.max_n_features, self.n_active_features + self.feature_dim_increase_step)

    def get_active_feature_mask(self) -> torch.Tensor:
        if self.feature_type == "sh":
            current_sh_degree = self.n_active_features
            max_sh_degree = self.max_n_features
            active_features = sh_degree_to_num_features(current_sh_degree)
            num_features = sh_degree_to_num_features(max_sh_degree)
        else:
            active_features = self.n_active_features
            num_features = self.max_n_features
        mask = torch.zeros((1, num_features), device=self.device, dtype=self.get_features().dtype)
        mask[0, :active_features] = 1.0
        return mask

    def clamp_density(self):
        updated_densities = torch.clamp(self.get_density(), min=1e-4, max=1.0 - 1e-4)
        optimizable_tensors = self.replace_tensor_to_optimizer(updated_densities, "density")
        self.density = optimizable_tensors["density"]

    def _get_actor_adjusted_means(
        self, means: torch.Tensor, times: torch.Tensor, ids: torch.Tensor, calc_vels: bool = True
    ):
        means_in_world = means.clone()
        boxes2world, _ = self.dynamic_actors.get_boxes2world(times, flatten=False)
        boxes2world = boxes2world.squeeze(0)
        if self.training:
            flip_matrix = torch.eye(4, device=boxes2world.device).unsqueeze(0).repeat(boxes2world.shape[0], 1, 1)
            flip_matrix[:, 0, 0] += (
                (torch.rand(boxes2world.shape[0], device=boxes2world.device)) < 0.5
            ) * -2
            boxes2world = boxes2world @ flip_matrix
        boxes2world = boxes2world[..., :3, :]  # remove the last row of the pose matrix
        num_actors = self.dynamic_actors.actor_sizes.shape[0]
        actor_idx = (ids < num_actors).squeeze().nonzero().squeeze()
        curr_ids = ids.index_select(0, actor_idx).squeeze().to(torch.long)

        vels_in_world = None
        b2w_per_pt = boxes2world.index_select(dim=0, index=curr_ids)
        if calc_vels and len(boxes2world) > 0:
            lin_vel, ang_vel = self.dynamic_actors.get_velocities(times).split([3, 3], dim=-1)
            lin_vel = lin_vel.squeeze(0).squeeze(0)
            ang_vel = ang_vel.squeeze(0).squeeze(0)

            vels_in_world = torch.zeros_like(means)
            angle_vel_in_box = torch.cross(
                ang_vel.index_select(dim=0, index=curr_ids), means.index_select(0, actor_idx)
            )
            vels_in_world[actor_idx] += lin_vel.index_select(dim=0, index=curr_ids) + transform_points_pairwise(
                angle_vel_in_box, b2w_per_pt, with_translation=False
            )

        means_in_world[actor_idx] = transform_points_pairwise(means_in_world.index_select(0, actor_idx), b2w_per_pt)

        return means_in_world, vels_in_world

    def forward(self, batch: Batch, train=False, frame_id=0) -> dict[str, torch.Tensor]:
        """
        Args:
            batch: a Batch structure containing the input data
            train: a boolean indicating whether the model is in training mode
            frame_id: an integer indicating the frame id (default is 0)
        Returns:
            A dictionary containing the output of the model
        """
        positions_override = None
        if batch.frame_time is not None:
            query_time = torch.tensor([float(batch.frame_time)], dtype=torch.float32, device=self.device)
            positions_override, _ = self._get_actor_adjusted_means(self.positions, query_time, self.gaussian_ids, calc_vels=False)
        return self.renderer.render(self, batch, train, frame_id, positions_override=positions_override)

    def trace(self, rays_o, rays_d, T_to_world=None):
        """Traces the model with the given rays. This method is a convenience method for ray-traced inference mode.
        If T_to_world is None, the rays are assumed to be in world space.
        Otherwise, the rays are assumed to be in camera space.
        rays_ori: torch.Tensor  # [B, H, W, 3] ray origins in arbitrary space
        rays_dir: torch.Tensor  # [B, H, W, 3] ray directions in arbitrary space
        T_to_world: torch.Tensor  # [B, 4, 4] transformation matrix from the ray space to the world space
        """
        if T_to_world is None:
            T_to_world = torch.eye(4, dtype=rays_o.dtype, device=rays_o.device)[None]
        inputs = Batch(T_to_world=T_to_world, rays_ori=rays_o, rays_dir=rays_d)
        return self.renderer.render(self, inputs)

    @torch.no_grad()
    def export_ingp(self, mogt_path: str, force_half: bool):
        exporter = INGPExporter()
        exporter.export(self, Path(mogt_path), force_half=force_half)

    @torch.no_grad()
    def init_from_ingp(self, ingp_path, init_model=True):
        with gzip.open(ingp_path, "rb") as f:
            mogt_config = msgpack.unpackb(f.read())
        mog_num = mogt_config["mog_num"]
        self.n_active_features = self.max_n_features = mogt_config["mog_sph_degree"]
        import_dtype = np.float16 if mogt_config["precision"] == "half" else np.float32
        positions = (
            torch.from_numpy(np.frombuffer(mogt_config["mog_positions"], dtype=import_dtype))
            .to(device=self.device)
            .reshape(mog_num, 3)
        )
        scales = (
            torch.from_numpy(np.frombuffer(mogt_config["mog_scales"], dtype=import_dtype))
            .to(device=self.device)
            .reshape(mog_num, 3)
        )
        densities = (
            torch.from_numpy(np.frombuffer(mogt_config["mog_densities"], dtype=import_dtype))
            .to(device=self.device)
            .reshape(mog_num, 1)
        )
        rotations = (
            torch.from_numpy(np.frombuffer(mogt_config["mog_rotations"], dtype=import_dtype))
            .to(device=self.device)
            .reshape(mog_num, 4)
        )
        n_features = sh_degree_to_specular_dim(self.max_n_features)
        features = (
            torch.from_numpy(np.frombuffer(mogt_config["mog_features"], dtype=import_dtype))
            .to(device=self.device)
            .reshape(mog_num, n_features + 3)
        )
        features_albedo, features_specular = torch.split(features, [3, n_features], dim=1)

        self.positions = torch.nn.Parameter(positions)
        self.rotation = torch.nn.Parameter(rotations)
        self.scale = torch.nn.Parameter(self.scale_activation_inv(scales))
        self.density = torch.nn.Parameter(self.density_activation_inv(densities))
        self.features_albedo = torch.nn.Parameter(features_albedo)
        self.features_specular = torch.nn.Parameter(features_specular)

        self.n_active_features = self.max_n_features

        if init_model:
            self.set_optimizable_parameters()
            self.setup_optimizer()
            self.validate_fields()

    @torch.no_grad()
    def export_ply(self, mogt_path: str):
        exporter = PLYExporter()
        exporter.export(self, Path(mogt_path))

    @torch.no_grad()
    def init_from_ply(self, mogt_path: str, init_model=True):
        plydata = PlyData.read(mogt_path)

        mogt_pos = np.stack(
            (
                np.asarray(plydata.elements[0]["x"]),
                np.asarray(plydata.elements[0]["y"]),
                np.asarray(plydata.elements[0]["z"]),
            ),
            axis=1,
        )
        mogt_densities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        num_gaussians = mogt_pos.shape[0]
        mogt_albedo = np.zeros((num_gaussians, 3))
        mogt_albedo[:, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        mogt_albedo[:, 1] = np.asarray(plydata.elements[0]["f_dc_1"])
        mogt_albedo[:, 2] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split("_")[-1]))
        num_speculars = (self.max_n_features + 1) ** 2 - 1
        expected_extra_f_count = 3 * num_speculars

        mogt_specular = np.zeros((num_gaussians, expected_extra_f_count))
        if len(extra_f_names) == expected_extra_f_count:
            # Full spherical harmonics data available
            for idx, attr_name in enumerate(extra_f_names):
                mogt_specular[:, idx] = np.asarray(plydata.elements[0][attr_name])
            mogt_specular = mogt_specular.reshape((num_gaussians, 3, num_speculars))
            mogt_specular = mogt_specular.transpose(0, 2, 1).reshape((num_gaussians, num_speculars * 3))
        elif len(extra_f_names) == 0:
            # Only DC components available, create zero-filled higher-order harmonics
            logger.info(f"PLY file only contains DC components, initializing higher-order spherical harmonics to zero")
        else:
            # Partial data - this is unexpected
            raise ValueError(
                f"Unexpected number of f_rest_ properties: found {len(extra_f_names)}, expected {expected_extra_f_count} or 0"
            )

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key=lambda x: int(x.split("_")[-1]))
        mogt_scales = np.zeros((num_gaussians, len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            mogt_scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
        mogt_rotation = np.zeros((num_gaussians, len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            mogt_rotation[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self.positions = torch.nn.Parameter(torch.tensor(mogt_pos, dtype=self.positions.dtype, device=self.device))
        self.features_albedo = torch.nn.Parameter(
            torch.tensor(mogt_albedo, dtype=self.features_albedo.dtype, device=self.device)
        )
        self.features_specular = torch.nn.Parameter(
            torch.tensor(mogt_specular, dtype=self.features_specular.dtype, device=self.device)
        )
        self.density = torch.nn.Parameter(torch.tensor(mogt_densities, dtype=self.density.dtype, device=self.device))
        self.scale = torch.nn.Parameter(torch.tensor(mogt_scales, dtype=self.scale.dtype, device=self.device))
        self.rotation = torch.nn.Parameter(torch.tensor(mogt_rotation, dtype=self.rotation.dtype, device=self.device))

        self.n_active_features = self.max_n_features

        if init_model:
            self.set_optimizable_parameters()
            self.setup_optimizer()
            self.validate_fields()

    def copy_fields(self, other, deepcopy=False):
        """Copies fields from other onto self"""
        if self.optimizer is not None:
            raise NotImplementedError(
                "Operations that create copies of the model during training " "are currently not supported."
            )

        if deepcopy:
            self.positions = torch.nn.Parameter(other.positions.clone())
            self.rotation = torch.nn.Parameter(other.rotation.clone())
            self.scale = torch.nn.Parameter(other.scale.clone())
            self.density = torch.nn.Parameter(other.density.clone())
            self.features_albedo = torch.nn.Parameter(other.features_albedo.clone())
            self.features_specular = torch.nn.Parameter(other.features_specular.clone())
        else:  # shared tensors
            self.positions = torch.nn.Parameter(other.positions)
            self.rotation = torch.nn.Parameter(other.rotation)
            self.scale = torch.nn.Parameter(other.scale)
            self.density = torch.nn.Parameter(other.density)
            self.features_albedo = torch.nn.Parameter(other.features_albedo)
            self.features_specular = torch.nn.Parameter(other.features_specular)
        self.max_sh_degree = other.max_sh_degree
        self.n_active_features = other.n_active_features
        self.scene_extent = other.scene_extent
        self.progressive_training = other.progressive_training
        self.feature_dim_increase_interval = other.feature_dim_increase_interval
        self.feature_dim_increase_step = other.feature_dim_increase_step
        self.background = other.background
        self.validate_fields()

    def clone(self):
        other = MixtureOfGaussians(conf=self.conf, scene_extent=self.scene_extent)
        other.copy_fields(self, deepcopy=True)
        return other

    def __getitem__(self, idx):
        sliced = MixtureOfGaussians(conf=self.conf, scene_extent=self.scene_extent)
        sliced.copy_fields(self, deepcopy=False)
        sliced.positions = torch.nn.Parameter(sliced.positions[idx])
        sliced.rotation = torch.nn.Parameter(sliced.rotation[idx])
        sliced.scale = torch.nn.Parameter(sliced.scale[idx])
        sliced.density = torch.nn.Parameter(sliced.density[idx])
        sliced.features_albedo = torch.nn.Parameter(sliced.features_albedo[idx])
        sliced.features_specular = torch.nn.Parameter(sliced.features_specular[idx])
        return sliced

    def __len__(self):
        return self.positions.shape[0] if self.positions is not None else 0
