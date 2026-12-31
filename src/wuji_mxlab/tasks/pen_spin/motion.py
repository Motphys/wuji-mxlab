# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Standalone pen clip catalog and fixed-wrist reference tensors.

Adapted from wuji-mjlab pen_spin/tooling/{clip_store,recipe}.py and
mdp/{commands,observations}.py. No mjlab runtime dependency. Source NPZ poses
use wxyz; every public pose tensor here uses xyz + **xyzw** (Motrix convention).
Clip ranges are half-open and derivatives never cross clip boundaries.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES, LINK_NAMES
from wuji_mxlab.tasks.pen_spin.tooling.recipe import resolve_recipe

FIXED_WRIST_WXYZ = (
    -0.028110361960901435,
    0.00300004,
    0.4952974018391883,
    0.5416752204197018,
    0.45451947767204376,
    0.45451947767204376,
    0.5416752204197018,
)


def _quat(q):
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    if not torch.isfinite(q).all() or torch.any(norm <= 0):
        raise ValueError("pose contains invalid/zero quaternion")
    return q / norm


def _mul(a, b):
    av, bv = a[..., :3], b[..., :3]
    aw, bw = a[..., 3:], b[..., 3:]
    return torch.cat((aw * bv + bw * av + torch.linalg.cross(av, bv), aw * bw - (av * bv).sum(-1, keepdim=True)), -1)


def _inv(q):
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def _apply(q, p):
    v, w = q[..., :3], q[..., 3:]
    uv = torch.linalg.cross(v, p)
    return p + 2 * (w * uv + torch.linalg.cross(v, uv))


def _pose(raw):
    # Convert exactly once at file boundary: NPZ wxyz -> public xyzw.
    return torch.cat((raw[..., :3], _quat(raw[..., [4, 5, 6, 3]])), -1)


def _diff(value, dt):
    result = torch.zeros_like(value)
    if len(value) > 1:
        result[:-1] = (value[1:] - value[:-1]) / dt
        result[-1] = result[-2]
    return result


def object_velocity_from_pose(pose: torch.Tensor, *, frame_dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    if not math.isfinite(frame_dt) or frame_dt <= 0 or pose.ndim != 2 or pose.shape[-1] != 7:
        raise ValueError("expected (frames,7) pose and finite positive frame_dt")
    angular = torch.zeros_like(pose[:, :3])
    if len(pose) > 1:
        delta = _quat(_mul(pose[1:, 3:], _inv(pose[:-1, 3:])))
        delta = torch.where(delta[:, 3:] < 0, -delta, delta)
        sin = torch.linalg.vector_norm(delta[:, :3], dim=-1, keepdim=True)
        step = delta[:, :3] / sin.clamp_min(1e-8) * (2 * torch.atan2(sin, delta[:, 3:]) / frame_dt)
        angular[:-1], angular[-1] = step, step[-1]
    return _diff(pose[:, :3], frame_dt), angular


def axis_points(pose: torch.Tensor, radius_m: float = 0.10, *, bounded_scale_m: float | None = None) -> torch.Tensor:
    """Shaft points from build-validated geometry; shaft roll carries no information."""
    # Avoid a host-to-device copy when called inside a captured CUDA graph.
    local = pose.new_zeros((2, 3))
    local[0, 0].fill_(radius_m)
    local[1, 0].fill_(-radius_m)
    q = pose[..., None, 3:].expand(*pose.shape[:-1], 2, 4)
    points = _apply(q, local.expand(*pose.shape[:-1], 2, 3)) + pose[..., None, :3]
    if bounded_scale_m is not None:
        points = bounded_scale_m * torch.tanh(points / bounded_scale_m)
    return points


@dataclass(frozen=True)
class MotionReference:
    frame_dt: float
    clip_ids: tuple[str, ...]
    trajectory_starts: torch.Tensor
    trajectory_ends: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    wrist_pose_w: torch.Tensor
    object_pose: torch.Tensor  # wrist-local xyz+xyzw
    object_pose_w: torch.Tensor
    object_linvel_w: torch.Tensor
    object_angvel_w: torch.Tensor
    link_pos: torch.Tensor  # wrist-local, (frames,21,3)
    joint_names: tuple[str, ...] = JOINT_NAMES
    link_names: tuple[str, ...] = LINK_NAMES

    @property
    def trajectory_lengths(self) -> torch.Tensor:
        return self.trajectory_ends - self.trajectory_starts

    def frame_ids(self, trajectory_ids: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        """Clamp time independently within each clip, never into the next clip."""
        lengths = self.trajectory_lengths[trajectory_ids]
        return self.trajectory_starts[trajectory_ids] + steps.clamp_min(0).minimum(lengths - 1)

    def require_control_dt(self, step_dt: float) -> None:
        if not math.isfinite(step_dt) or step_dt <= 0 or abs(self.frame_dt - step_dt) > 1e-3 * step_dt:
            raise ValueError("control step_dt must match clip frame_dt; no implicit time warp")


def load_motion(
    recipe_path: str | Path,
    *,
    clips_root: str | Path | None = None,
    device: str | torch.device = "cpu",
    verify_hashes: bool = True,
    fixed_wrist_pose_wxyz: Sequence[float] = FIXED_WRIST_WXYZ,
) -> MotionReference:
    recipe = resolve_recipe(recipe_path, clips_root=clips_root, verify_clip_hashes=verify_hashes)
    fixed = torch.as_tensor(fixed_wrist_pose_wxyz, dtype=torch.float32)
    if fixed.shape != (7,) or not torch.isfinite(fixed).all():
        raise ValueError("fixed wrist pose must have seven finite values")
    fixed = _pose(fixed)
    rows = []
    for clip in recipe.clips:
        with np.load(clip.npz_path, allow_pickle=False) as data:
            arrays = {
                k: torch.tensor(data[k], dtype=torch.float32)
                for k in ("reference_qpos", "wrist_pose_w", "object_pose_w", "link_pos_w")
            }
        frames = arrays["reference_qpos"].shape[0]
        for key, shape in (
            ("reference_qpos", (frames, 20)),
            ("wrist_pose_w", (frames, 7)),
            ("object_pose_w", (frames, 7)),
            ("link_pos_w", (frames, 21, 3)),
        ):
            value = arrays[key]
            if frames < 1 or tuple(value.shape) != shape or not torch.isfinite(value).all():
                raise ValueError(f"invalid {key} in {clip.clip_id}: expected finite {shape}")
        wrist, obj = _pose(arrays["wrist_pose_w"]), _pose(arrays["object_pose_w"])
        inv = _inv(wrist[:, 3:])
        obj_local = torch.cat((_apply(inv, obj[:, :3] - wrist[:, :3]), _quat(_mul(inv, obj[:, 3:]))), -1)
        links = _apply(inv[:, None, :].expand(frames, 21, 4), arrays["link_pos_w"] - wrist[:, None, :3])
        wrist_fixed = fixed.expand(frames, 7).clone()
        obj_world = torch.cat(
            (
                _apply(fixed[3:].expand(frames, 4), obj_local[:, :3]) + fixed[:3],
                _quat(_mul(fixed[3:].expand(frames, 4), obj_local[:, 3:])),
            ),
            -1,
        )
        linear, angular = object_velocity_from_pose(obj_world, frame_dt=recipe.frame_dt)
        rows.append(
            dict(
                joint_pos=arrays["reference_qpos"],
                joint_vel=_diff(arrays["reference_qpos"], recipe.frame_dt),
                wrist_pose_w=wrist_fixed,
                object_pose=obj_local,
                object_pose_w=obj_world,
                object_linvel_w=linear,
                object_angvel_w=angular,
                link_pos=links,
            )
        )
    lengths = torch.tensor([len(row["joint_pos"]) for row in rows], device=device, dtype=torch.long)
    ends = lengths.cumsum(0)
    return MotionReference(
        recipe.frame_dt,
        tuple(c.clip_id for c in recipe.clips),
        torch.cat((ends.new_zeros(1), ends[:-1])),
        ends,
        **{key: torch.cat([row[key] for row in rows]).to(device) for key in rows[0]},
    )
