# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Pen tracking rewards."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.rewards import RewardRuntime, RewardTerm, RewardTermCfg
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.sensor import SensorSelector

from wuji_mxlab.tasks.pen_spin.mdp.helpers import object_pose_wrist_local, position_error, world_points_to_wrist_local
from wuji_mxlab.tasks.pen_spin.motion import axis_points
from wuji_mxlab.tasks.pen_spin.sensors import ACTUATOR_NAMES, FORCE_SENSOR_NAMES, SELF_CONTACT_PAIRS


def pen_self_collision_indices() -> torch.Tensor:
    """Build the contact-pair lookup once while assembling the reward config."""
    primaries = tuple(
        f"right_finger{f}_{part}_col" for f in range(1, 6) for part in ("link2", "link3", "link4", "tip_sensor")
    )
    return torch.tensor(
        [[index for index, pair in enumerate(SELF_CONTACT_PAIRS) if geom in pair] for geom in primaries],
        dtype=torch.long,
    )


def finger_self_collision_penalty(
    ctx: ManagerContext, pair_indices: torch.Tensor, *, pen_self_pairs: torch.Tensor
) -> torch.Tensor:
    found = (pen_self_pairs[:, pair_indices] > 0).any(-1).reshape(-1, 5, 4)
    return found[:, :, :2].float().sum((1, 2)) + (found[:, :, 2] | found[:, :, 3]).float().sum(1)


def object_position_tracking_reward(
    ctx: ManagerContext,
    sigma: float,
    *,
    object_pos: torch.Tensor,
    palm_pos: torch.Tensor,
    palm_quat: torch.Tensor,
) -> torch.Tensor:
    error = position_error(
        object_pos=object_pos,
        palm_pos=palm_pos,
        palm_quat=palm_quat,
        reference_pos=ctx.commands["motion"].object_pose[:, :3],
    )
    return torch.exp(-(error / sigma).square())


def object_axis_point_tracking_reward(
    ctx: ManagerContext,
    sigma: float,
    *,
    object_pos: torch.Tensor,
    object_quat: torch.Tensor,
    palm_pos: torch.Tensor,
    palm_quat: torch.Tensor,
) -> torch.Tensor:
    error = torch.linalg.vector_norm(
        axis_points(
            object_pose_wrist_local(
                object_pos=object_pos, object_quat=object_quat, palm_pos=palm_pos, palm_quat=palm_quat
            )
        )
        - ctx.commands["motion"].object_axis_points,
        dim=-1,
    ).mean(-1)
    return torch.exp(-(error / sigma).square())


def joint_position_tracking_reward(
    ctx: ManagerContext, sigma: float, joint_range: torch.Tensor, *, joint_pos: torch.Tensor
) -> torch.Tensor:
    return torch.exp(-((joint_pos - ctx.commands["motion"].joint_pos).abs() / joint_range / sigma).square()).mean(-1)


def link_position_tracking_reward(
    ctx: ManagerContext,
    sigma: float,
    *,
    link_pos: torch.Tensor,
    palm_pos: torch.Tensor,
    palm_quat: torch.Tensor,
) -> torch.Tensor:
    error = torch.linalg.vector_norm(
        world_points_to_wrist_local(link_pos=link_pos, palm_pos=palm_pos, palm_quat=palm_quat)
        - ctx.commands["motion"].link_pos,
        dim=-1,
    )
    return torch.exp(-(error / sigma).square()).mean(-1)


def action_rate_combined(ctx: ManagerContext) -> torch.Tensor:
    state = ctx.actions["joint_pos"]
    previous_previous = state.history(2)
    action, previous = (state.current(), state.previous())
    return ((action - previous).square() + (action - 2 * previous + previous_previous).square()).sum(-1)


def normalized_joint_torques_l2(
    ctx: ManagerContext, *, actuator_force: torch.Tensor, nominal_force_range: torch.Tensor
) -> torch.Tensor:
    """Normalize against nominal model limits, independent of effort randomization."""
    return (actuator_force / nominal_force_range[:, 1]).square().sum(-1)


@dataclass(frozen=True)
class SustainedOvercurrent(RewardRuntime):
    """Leaky per-actuator load integral, private to this reward instance."""

    charge: torch.Tensor
    charge_s: float
    leak_s: float
    threshold: float

    def update(self, ctx: ManagerContext, *, actuator_force: torch.Tensor, force_range: torch.Tensor) -> None:
        limits = force_range[..., 1]
        enabled = limits > 0
        # Disabled actuators contribute no new load; existing charge still leaks.
        load = actuator_force.abs() / torch.where(enabled, limits, 1.0)
        load = torch.where(enabled, load.clamp(max=1.0), 0.0)
        self.charge.add_(ctx.dt * (load / self.charge_s - self.charge / self.leak_s))
        self.charge.clamp_(0.0, 1.0)

    def compute(self, ctx: ManagerContext) -> torch.Tensor:
        return (self.charge - self.threshold).clamp_min(0.0).sum(-1) / (1.0 - self.threshold)

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        self.charge[env_ids] = 0.0


@configclass(kw_only=True)
class SustainedOvercurrentCfg(RewardTermCfg):
    charge_s: float = 1.0
    leak_s: float = 2.0
    threshold: float = 0.8

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        if not all(math.isfinite(t) and t > 0 for t in (self.charge_s, self.leak_s)):
            raise ValueError("charge_s and leak_s must be finite and positive")
        if not 0 <= self.threshold < 1:
            raise ValueError("overcurrent threshold must be in [0, 1)")
        return RewardTerm(
            SustainedOvercurrent(
                charge=torch.zeros(ctx.num_envs, len(ACTUATOR_NAMES)),
                charge_s=self.charge_s,
                leak_s=self.leak_s,
                threshold=self.threshold,
            ),
            kwargs={
                "actuator_force": SensorSelector(names=FORCE_SENSOR_NAMES).values,
                "force_range": ActuatorSelector(entity=None, names=ACTUATOR_NAMES).force_range,
            },
        )
