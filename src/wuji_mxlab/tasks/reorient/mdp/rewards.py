# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Hand2 reward terms and build-time collision indexing."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.rewards import RewardRuntime, RewardTerm, RewardTermCfg

from wuji_mxlab.tasks.reorient.math import quat_error_magnitude
from wuji_mxlab.tasks.reorient.mdp.actions import JointPositionOffsetEMAAction
from wuji_mxlab.tasks.reorient.sensors import GEOMS
from wuji_mxlab.utils.curriculum import linear_progress, ramp_bounds


def cage_penalty(ctx: ManagerContext) -> torch.Tensor:
    cage = ctx.shared["cage"]
    return cage.outside.float() * cage.progress * 4.0


def tip_slide_penalty(
    ctx: ManagerContext,
    threshold: float,
    *,
    object_linvel: torch.Tensor,
    tip_contact_found: torch.Tensor,
    tip_site_linvel: torch.Tensor,
) -> torch.Tensor:
    found = tip_contact_found.reshape(-1, 5, 2)
    touching = (found > threshold).any(-1)
    velocity = tip_site_linvel.reshape(-1, 5, 3)
    relative_speed = torch.linalg.vector_norm(velocity - object_linvel[:, None, :], dim=-1)
    return (relative_speed * touching).sum(-1)


def palm_detach_reward(
    ctx: ManagerContext, *, distal_contact_found: torch.Tensor, palm_contact_found: torch.Tensor
) -> torch.Tensor:
    palm = (palm_contact_found > 0).any(-1)
    distal = (distal_contact_found > 0).any(-1)
    return (~palm & distal).float()


def finger_self_collision_indices() -> torch.Tensor:
    """Precompute pair incidence in contact-query order for finger primaries including covers."""
    pairs = tuple(combinations(GEOMS, 2))
    return torch.tensor(
        [
            [index for index, pair in enumerate(pairs) if primary in pair]
            for primary in GEOMS
            if primary.startswith("right_finger")
        ],
        dtype=torch.int64,
    )


def finger_self_collision_penalty(
    ctx: ManagerContext, pair_indices: torch.Tensor, *, finger_self_pairs: torch.Tensor
) -> torch.Tensor:
    pairs = finger_self_pairs > 0
    touching = pairs[:, pair_indices[:, 0]]
    for neighbor in range(1, pair_indices.shape[1]):
        touching = touching | pairs[:, pair_indices[:, neighbor]]
    return touching.float().sum(-1)


def tolerance_linear(value: torch.Tensor, bounds: tuple[float, float], margin: float) -> torch.Tensor:
    lower, upper = bounds
    in_bounds = (value >= lower) & (value <= upper)
    if margin <= 0.0:
        return in_bounds.float()
    distance = torch.maximum((lower - value).clamp_min(0.0), (value - upper).clamp_min(0.0))
    return torch.where(in_bounds, torch.ones_like(distance), (1.0 - distance / margin).clamp_min(0.0))


def orientation_alignment(
    ctx: ManagerContext, bound: float, margin: float, *, object_quat: torch.Tensor
) -> torch.Tensor:
    error = quat_error_magnitude(object_quat, ctx.commands["reorient"].command)
    return tolerance_linear(error, (0.0, bound), margin)


def hand_pose_penalty(ctx: ManagerContext, *, joint_pos: torch.Tensor) -> torch.Tensor:
    return (joint_pos - ctx.actions["joint_pos"].default_joint_pos).square().sum(-1)


def action_rate_combined(ctx: ManagerContext) -> torch.Tensor:
    """First and second differences of the policy output before clamping."""
    action = ctx.actions["joint_pos"]
    current, previous = action.current(), action.previous()
    return (current - previous).square().sum(-1) + (current - 2.0 * previous + action.history(2)).square().sum(-1)


def action_sat_hinge(ctx: ManagerContext, threshold: float, max_excess: float) -> torch.Tensor:
    excess = (ctx.actions["joint_pos"].current().abs() - threshold).clamp(0.0, max_excess)
    return excess.square().sum(-1)


@dataclass(frozen=True)
class TargetDifferencePenalty(RewardRuntime):
    """First or second difference of EMA targets, with per-episode history."""

    history: torch.Tensor
    penalty: torch.Tensor
    ramp_steps: tuple[float, float]

    def update(self, ctx: ManagerContext) -> None:
        current = ctx.actions["joint_pos"].processed_action
        order = self.history.shape[0]
        if order == 1:
            delta = current - self.history[0]
        else:
            delta = current - 2.0 * self.history[0] + self.history[1]
        value = torch.where(ctx.episode_steps >= order, delta.square().sum(-1), 0.0)
        start, end = self.ramp_steps
        if end:
            # The transition runs before the framework advances common_steps.
            progress = linear_progress(ctx.common_steps + 1, start, end)
            value = value * progress.clamp_min(0.2)
        self.penalty.copy_(value)
        if order == 1:
            self.history[0].copy_(current)
        else:
            # Snapshot both targets together: sequential overlapping copies can
            # collapse the history to one frame with CPU Inductor.
            self.history.copy_(torch.stack((current, self.history[0])))

    def compute(self, ctx: ManagerContext) -> torch.Tensor:
        return self.penalty

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        self.history[:, env_ids] = 0.0
        self.penalty[env_ids] = 0.0


@configclass(kw_only=True)
class TargetDifferencePenaltyCfg(RewardTermCfg):
    order: int
    ramp_fractions: tuple[float, float] | None = None

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        if self.order not in (1, 2):
            raise ValueError("Target difference order must be 1 or 2")
        ramp = (
            (0.0, 0.0) if self.ramp_fractions is None else ramp_bounds(ctx.cfg.max_common_steps, *self.ramp_fractions)
        )
        action = ctx.actions["joint_pos"]
        if not isinstance(action, JointPositionOffsetEMAAction):
            raise TypeError("Target differences require JointPositionOffsetEMAAction")
        target = action.processed_action
        return RewardTerm(
            TargetDifferencePenalty(
                history=target.new_zeros((self.order, *target.shape)),
                penalty=target.new_zeros(ctx.num_envs),
                ramp_steps=ramp,
            )
        )


def hold_escalation(ctx: ManagerContext) -> torch.Tensor:
    command = ctx.commands["reorient"]
    return (command.in_success_window & command.within_threshold).float() * command.reward_hold_counter_snapshot.float()


def torque_penalty(ctx: ManagerContext, *, actuator_force: torch.Tensor) -> torch.Tensor:
    """Match the raw-force fallback used by source mjlab 1.6.0 EntityData."""
    return actuator_force.square().sum(dim=-1)
