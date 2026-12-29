# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Pen tracking metrics."""

from __future__ import annotations

import torch
from motrix_env_core.manager.context import ManagerContext

from wuji_mxlab.tasks.pen_spin.mdp.helpers import position_error, shaft_angle_error


def tracking_metrics(
    ctx: ManagerContext,
    *,
    object_pos: torch.Tensor,
    object_quat: torch.Tensor,
    palm_pos: torch.Tensor,
    palm_quat: torch.Tensor,
) -> None:
    """Publish evaluated-frame errors using the same valid lanes for both means."""
    reference = ctx.commands["motion"].object_pose
    distance = position_error(
        object_pos=object_pos, palm_pos=palm_pos, palm_quat=palm_quat, reference_pos=reference[:, :3]
    )
    angle = shaft_angle_error(object_quat=object_quat, palm_quat=palm_quat, reference_quat=reference[:, 3:])
    errors = torch.stack((distance, angle), dim=-1)
    valid = ~ctx.sim_failed & torch.isfinite(errors).all(-1)
    count = valid.sum()
    means = torch.where(valid[:, None], errors, 0).sum(0) / count.clamp_min(1)
    ctx.metrics["pen/step_position_m"].copy_(means[0])
    ctx.metrics["pen/step_shaft_rad"].copy_(means[1])
    ctx.metrics["pen/step_tracking_invalid_fraction"].copy_((~valid).float().mean())


def action_acc_sq(ctx: ManagerContext) -> torch.Tensor:
    """Squared second action difference; borrow the framework-owned history."""
    state = ctx.actions["joint_pos"]
    current, previous = state.current(), state.previous()
    previous_previous = state.history(2)
    return (current - 2 * previous + previous_previous).square().sum(-1)


def joint_vel_rms(ctx: ManagerContext, *, joint_vel: torch.Tensor) -> torch.Tensor:
    """RMS joint velocity (rad/s) independently for each environment."""
    return joint_vel.square().mean(-1).sqrt()


def actuator_saturation_share(
    ctx: ManagerContext, *, actuator_force: torch.Tensor, force_range: torch.Tensor
) -> torch.Tensor:
    """Share at 98% of the effective effort limit, in matching actuator order."""
    limits = force_range[..., 1]
    return ((limits > 0) & (actuator_force.abs() >= 0.98 * limits)).float().mean(-1)
