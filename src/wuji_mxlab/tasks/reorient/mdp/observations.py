# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Policy and privileged critic observations; history is manager-owned."""

from __future__ import annotations

import math

import torch
from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.math.quaternion import inverse, mul, rotate_inverse
from motrix_env_core.math.rotation import quat_to_mat

from wuji_mxlab.tasks.reorient.math import random_quat_from_uniform


def normalized_joint_pos(position: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """Source normalization, including epsilon and saturation."""
    center = 0.5 * (lower + upper)
    half_range = 0.5 * (upper - lower)
    return ((position - center) / (half_range + 1e-06)).clamp(-1.0, 1.0)


def goal_rot_err_6d_from_quats(
    object_quat: torch.Tensor, goal_quat: torch.Tensor, tag_quat: torch.Tensor
) -> torch.Tensor:
    """Flatten the LAST two matrix rows of cube_tag * inverse(goal_tag).

    This is intentionally not core.quaternion.matrix6d (which selects the first
    two rows). All three input quaternions have runtime xyzw ordering.
    """
    tag_inv = inverse(tag_quat)
    cube_tag = mul(tag_inv, object_quat)
    goal_tag = mul(tag_inv, goal_quat)
    error = mul(cube_tag, inverse(goal_tag))
    return quat_to_mat(error).flatten(start_dim=-2)[..., 3:]


def joint_pos_limit_normalized(ctx: ManagerContext, *, joint_pos: torch.Tensor) -> torch.Tensor:
    action = ctx.actions["joint_pos"]
    return normalized_joint_pos(joint_pos, action.lower_limits, action.upper_limits)


def joint_pos_target_error(ctx: ManagerContext, *, joint_pos: torch.Tensor) -> torch.Tensor:
    action = ctx.actions["joint_pos"]
    joint = joint_pos_limit_normalized(ctx, joint_pos=joint_pos)
    target = normalized_joint_pos(action.processed_action, action.lower_limits, action.upper_limits)
    return joint - target


def cube_pos_in_tag(
    ctx: ManagerContext,
    *,
    object_pos: torch.Tensor,
    tag_pos: torch.Tensor,
    tag_quat: torch.Tensor,
    injection_prob: float = 0.0,
) -> torch.Tensor:
    position = rotate_inverse(tag_quat[:, 0], object_pos - tag_pos[:, 0])
    if injection_prob:
        inject = ctx.rand.uniform_like(position[:, :1]) < injection_prob
        position = torch.where(inject, ctx.rand.uniform_like(position) - 0.5, position)
    return position


def goal_rot_err_6d(
    ctx: ManagerContext,
    *,
    object_quat: torch.Tensor,
    tag_quat: torch.Tensor,
    injection_prob: float = 0.0,
    noise_std: float = 0.0,
) -> torch.Tensor:
    rotation = goal_rot_err_6d_from_quats(object_quat, ctx.commands["reorient"].command, tag_quat[:, 0])
    if injection_prob:
        inject = ctx.rand.uniform_like(rotation[:, :1]) < injection_prob
        random_quat = random_quat_from_uniform(ctx.rand.uniform_like(rotation[:, :3]))
        rotation = torch.where(inject, quat_to_mat(random_quat).flatten(1)[:, 3:], rotation)
    if noise_std:
        uniform = ctx.rand.uniform_like(rotation).clamp(1e-7, 1.0 - 1e-7)
        rotation = rotation + math.sqrt(2.0) * torch.erfinv(2.0 * uniform - 1.0) * noise_std
    return rotation


def previous_raw_action(ctx: ManagerContext) -> torch.Tensor:
    return ctx.actions["joint_pos"].previous()


def joint_offset(ctx: ManagerContext, *, joint_pos: torch.Tensor) -> torch.Tensor:
    return joint_pos - ctx.actions["joint_pos"].default_joint_pos


def fingertip_position(ctx: ManagerContext, offset: torch.Tensor, *, tip_pos: torch.Tensor) -> torch.Tensor:
    return ((tip_pos - offset) * 5.0).flatten(start_dim=1)


def root_ang_vel_w(ctx: ManagerContext, *, object_angvel: torch.Tensor) -> torch.Tensor:
    return object_angvel


def perturbation_direction(ctx: ManagerContext) -> torch.Tensor:
    return ctx.shared["disturbance"].direction


def perturbation_velocity(ctx: ManagerContext) -> torch.Tensor:
    return ctx.shared["disturbance"].velocity


def command_state_progress(ctx: ManagerContext) -> torch.Tensor:
    goal = ctx.commands["reorient"]
    return torch.stack(
        (
            goal.hold_counter.float() / goal.success_hold_steps,
            goal.reward_window_timer.float() / goal.goal_switch_delay,
            ctx.episode_steps.float() / ctx.max_episode_steps,
            goal.goal_reach_count.float(),
        ),
        dim=-1,
    )


def cage_counter_progress(ctx: ManagerContext) -> torch.Tensor:
    return ctx.shared["cage"].progress.clamp(max=1.0)[:, None]


def palm_rot_6d_w(ctx: ManagerContext, *, palm_quat: torch.Tensor) -> torch.Tensor:
    return quat_to_mat(palm_quat).flatten(1)[:, 3:]


def dr_params_privileged(
    ctx: ManagerContext,
    *,
    friction: torch.Tensor,
    nominal_friction: torch.Tensor,
    mass: torch.Tensor,
    nominal_mass: torch.Tensor,
    kp: torch.Tensor,
    nominal_kp: torch.Tensor,
    kd: torch.Tensor,
    nominal_kd: torch.Tensor,
    damp: torch.Tensor,
    nominal_damp: torch.Tensor,
    size: torch.Tensor,
    nominal_size: torch.Tensor,
) -> torch.Tensor:
    """Mean effective-to-nominal ratios in MJLab order; zero nominal damping stays zero."""

    def ratio(current: torch.Tensor, nominal: torch.Tensor) -> torch.Tensor:
        return (current / nominal.clamp_min(1e-8)).reshape(current.shape[0], -1).mean(-1)

    return torch.stack(
        (
            ratio(friction[:, :, 0], nominal_friction),
            ratio(mass, nominal_mass),
            ratio(kp, nominal_kp),
            ratio(kd, nominal_kd),
            ratio(damp, nominal_damp),
            ratio(size, nominal_size),
        ),
        dim=-1,
    )
