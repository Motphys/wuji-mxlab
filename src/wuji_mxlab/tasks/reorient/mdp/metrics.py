# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Reorientation diagnostics reduced over completed episodes."""

from __future__ import annotations

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.shared import SharedDataCfg
from motrix_env_core.math.quaternion import rotate_inverse

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES


def orientation_error(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["reorient"].ori_error.reshape(-1)


def success_event(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["reorient"].success_achieved.reshape(-1).float()


def cube_survival_steps(ctx: ManagerContext) -> torch.Tensor:
    # Metrics run before ArrayEnv commits the current transition.
    return (ctx.episode_steps + 1).float()


def success_interval_sum(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["reorient"].success_interval_sum


def goal_reach_count(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["reorient"].goal_reach_count.float()


def terminated_transition(ctx: ManagerContext) -> torch.Tensor:
    return ctx.terminated.reshape(-1).float()


def action_delta_rms(ctx: ManagerContext) -> torch.Tensor:
    action = ctx.actions["joint_pos"]
    return (action.current() - action.previous()).square().mean(-1).sqrt()


def action_jerk_rms(ctx: ManagerContext) -> torch.Tensor:
    action = ctx.actions["joint_pos"]
    return (action.current() - 2 * action.previous() + action.history(2)).square().mean(-1).sqrt()


def target_delta_abs_mean(ctx: ManagerContext) -> torch.Tensor:
    return ctx.actions["joint_pos"].target_delta


def cage_escape_frequency(ctx: ManagerContext) -> torch.Tensor:
    return (ctx.shared["cage"].counter > 0).float()


def fingertip_contact_count(ctx: ManagerContext, *, tip_contact_found: torch.Tensor) -> torch.Tensor:
    return (tip_contact_found.reshape(-1, 5, 2) > 0).any(-1).float().sum(-1)


def torque_saturation_ratio(
    ctx: ManagerContext, *, actuator_force: torch.Tensor, force_range: torch.Tensor
) -> torch.Tensor:
    limits = force_range.abs().amax(-1)
    return (actuator_force.reshape_as(limits).abs() > 0.9 * limits).float().mean(-1)


def joint_vel_rms(ctx: ManagerContext, *, velocity: torch.Tensor) -> torch.Tensor:
    return velocity.square().mean(-1).sqrt()


@configclass(kw_only=True)
class VelocitySnapshotCfg(SharedDataCfg):
    def __call__(self, ctx: BuildContext) -> torch.Tensor:
        return torch.empty(ctx.num_envs, len(JOINT_NAMES))


def snapshot_velocity(ctx: ManagerContext, env_ids: torch.Tensor, *, velocity: torch.Tensor) -> None:
    # Take the refreshed starting velocity, including reset rows, before the simulator advances.
    ctx.shared["start_velocity"].copy_(velocity)


def joint_acceleration_fd_rms(ctx: ManagerContext, *, velocity: torch.Tensor) -> torch.Tensor:
    """Control-period finite difference (rad/s²), not instantaneous solver acceleration."""
    return (velocity - ctx.shared["start_velocity"]).square().mean(-1).sqrt() / ctx.dt


def cube_height_above_palm(
    ctx: ManagerContext, *, palm_pos: torch.Tensor, palm_quat: torch.Tensor, object_pos: torch.Tensor
) -> torch.Tensor:
    return rotate_inverse(palm_quat, object_pos - palm_pos)[:, 1]


def finger_collision_frequency(ctx: ManagerContext, *, finger_self_pairs: torch.Tensor) -> torch.Tensor:
    return (finger_self_pairs > 0).any(-1).float()
