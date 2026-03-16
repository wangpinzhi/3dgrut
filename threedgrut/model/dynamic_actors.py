from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


def _pose_inverse(pose: torch.Tensor) -> torch.Tensor:
    """Invert a batched 4x4 pose tensor."""
    R = pose[..., :3, :3]
    t = pose[..., :3, 3:4]
    R_inv = R.transpose(-2, -1)
    t_inv = -R_inv @ t
    out = torch.zeros_like(pose)
    out[..., :3, :3] = R_inv
    out[..., :3, 3:4] = t_inv
    out[..., 3, 3] = 1.0
    return out


def transform_points_world_to_local(points_world: torch.Tensor, box2world: torch.Tensor) -> torch.Tensor:
    """Transform [N,3] points from world frame to one actor local frame."""
    world2box = _pose_inverse(box2world.unsqueeze(0))[0]
    R = world2box[:3, :3]
    t = world2box[:3, 3]
    return points_world @ R.T + t


def points_in_box(points_world: torch.Tensor, box2world: torch.Tensor, size_wlh: torch.Tensor) -> torch.Tensor:
    """Return mask for points inside actor box (wlh order)."""
    points_local = transform_points_world_to_local(points_world, box2world)
    half = size_wlh / 2.0
    return (
        (points_local[:, 0] >= -half[0])
        & (points_local[:, 0] <= half[0])
        & (points_local[:, 1] >= -half[1])
        & (points_local[:, 1] <= half[1])
        & (points_local[:, 2] >= -half[2])
        & (points_local[:, 2] <= half[2])
    )


@dataclass
class DynamicActorsConfig:
    actor_bbox_padding: tuple[float, float, float] = (0.25, 0.25, 0.1)


class DynamicActors(nn.Module):
    """Store actor trajectories and provide interpolated box2world poses."""

    def __init__(self, config: DynamicActorsConfig, trajectories: list[dict[str, Any]]):
        super().__init__()
        self.config = config
        self._populate(trajectories)

    def _populate(self, trajectories: list[dict[str, Any]]) -> None:
        if len(trajectories) == 0:
            self.n_actors = 0
            self.register_buffer("unique_timestamps", torch.zeros((0,), dtype=torch.float32))
            self.register_buffer("actor_poses_at_time", torch.zeros((0, 0, 4, 4), dtype=torch.float32))
            self.register_buffer("actor_present_at_time", torch.zeros((0, 0), dtype=torch.bool))
            self.register_buffer("actor_sizes", torch.zeros((0, 3), dtype=torch.float32))
            self.register_buffer("actor_padding", torch.tensor(self.config.actor_bbox_padding, dtype=torch.float32))
            return

        all_ts = sorted({float(t.item()) for traj in trajectories for t in traj["timestamps"]})
        unique_timestamps = torch.tensor(all_ts, dtype=torch.float32)
        n_times = len(all_ts)
        n_actors = len(trajectories)

        poses = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(n_times, n_actors, 1, 1)
        present = torch.zeros((n_times, n_actors), dtype=torch.bool)
        sizes = torch.zeros((n_actors, 3), dtype=torch.float32)

        for actor_i, traj in enumerate(trajectories):
            sizes[actor_i] = traj["dims"].to(torch.float32)
            traj_ts = traj["timestamps"].to(torch.float32)
            traj_pose = traj["poses"].to(torch.float32)
            for ti, t in enumerate(unique_timestamps):
                diff = torch.abs(traj_ts - t)
                nearest = int(diff.argmin().item())
                poses[ti, actor_i] = traj_pose[nearest]
                present[ti, actor_i] = bool(diff[nearest] < 1e-4)

        self.n_actors = n_actors
        self.register_buffer("unique_timestamps", unique_timestamps)
        self.register_buffer("actor_poses_at_time", poses)
        self.register_buffer("actor_present_at_time", present)
        self.register_buffer("actor_sizes", sizes)
        self.register_buffer("actor_padding", torch.tensor(self.config.actor_bbox_padding, dtype=torch.float32))

    def actor_bounds(self) -> torch.Tensor:
        return self.actor_sizes / 2.0 + self.actor_padding

    def get_boxes2world_per_actor(self, query_times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (boxes, valid) with shapes [Q,A,4,4] and [Q,A]."""
        if self.n_actors == 0:
            dev = query_times.device
            return torch.zeros((0, 0, 4, 4), device=dev), torch.zeros((0, 0), device=dev, dtype=torch.bool)

        qt = query_times.reshape(-1).to(torch.float32)
        ts = self.unique_timestamps.to(qt.device)
        right = torch.searchsorted(ts, qt).clamp(min=1, max=max(1, len(ts) - 1))
        left = right - 1
        t_left = ts[left]
        t_right = ts[right]
        frac = ((qt - t_left) / (t_right - t_left + 1e-8)).clamp(0.0, 1.0)

        pose_left = self.actor_poses_at_time[left].to(qt.device)    # [Q,A,4,4]
        pose_right = self.actor_poses_at_time[right].to(qt.device)  # [Q,A,4,4]
        valid = self.actor_present_at_time[left].to(qt.device) | self.actor_present_at_time[right].to(qt.device)

        # Translation: linear interpolation
        t0 = pose_left[..., :3, 3]
        t1 = pose_right[..., :3, 3]
        t_interp = t0 + (t1 - t0) * frac[:, None, None]

        # Rotation: nearest keyframe (simple and stable)
        use_right = (frac >= 0.5)[:, None, None, None]
        R_interp = torch.where(use_right, pose_right[..., :3, :3], pose_left[..., :3, :3])

        out = torch.eye(4, dtype=torch.float32, device=qt.device).view(1, 1, 4, 4).repeat(len(qt), self.n_actors, 1, 1)
        out[..., :3, :3] = R_interp
        out[..., :3, 3] = t_interp
        return out, valid

    def get_boxes2world(self, query_times: torch.Tensor, flatten: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        boxes, valid = self.get_boxes2world_per_actor(query_times)
        if flatten and valid.numel() > 0 and valid.any():
            q_idx, a_idx = torch.where(valid)
            return boxes[q_idx, a_idx], valid
        return boxes, valid
