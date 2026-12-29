# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Pen tracking actions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionCfg, ActionTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.write import SimWrite

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES
from wuji_mxlab.tasks.pen_spin.mdp.commands import SingleHandTrackingCommand


@dataclass(frozen=True)
class SingleHandResidualEMAAction(ActionTerm):
    reference_joint_pos: torch.Tensor
    encoder_bias: torch.Tensor
    processed_action: torch.Tensor  # EMA residual, not final target
    targets: torch.Tensor
    targets_valid: torch.Tensor
    mask_active: torch.Tensor
    mask_remaining: torch.Tensor
    mask_dofs: torch.Tensor
    scale: float
    alpha: float
    clip_low: float
    clip_high: float
    mask_prob: float
    mask_num_dofs: int
    mask_duration_min: int
    mask_duration_max: int

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        residual = (actions * self.scale).clamp(self.clip_low, self.clip_high)
        self.processed_action.copy_(self.alpha * residual + (1 - self.alpha) * self.processed_action)
        self._update_action_mask(ctx)

        target = self.reference_joint_pos + self.processed_action - self.encoder_bias
        frozen = (self.mask_active & self.targets_valid)[:, None] & self.mask_dofs
        self.targets.copy_(torch.where(frozen, self.targets, target))
        self.targets_valid.fill_(True)
        self.sim["ctrl"].copy_(self.targets)

    def _update_action_mask(self, ctx: ManagerContext) -> None:
        active = self.mask_active.clone()
        remaining = self.mask_remaining - 1
        expired = active & (remaining <= 0)
        self.mask_active.copy_(active & ~expired)
        self.mask_remaining.copy_(torch.where(active, remaining, self.mask_remaining))
        self.mask_dofs.copy_(self.mask_dofs & ~expired[:, None])
        # Scripted freezes still count down when random triggers are disabled.
        if self.mask_prob == 0.0:
            return

        strength = ctx.shared["disturbance_schedule"].strength(ctx.common_steps)
        curriculum = strength.expand(active.shape[0])
        fire = ~active & (ctx.rand.uniform_like(curriculum) < self.mask_prob * curriculum)
        # Fixed-shape full-batch random scores keep processing tensor-only.
        chosen = ctx.rand.uniform_like(self.processed_action).topk(self.mask_num_dofs, dim=1).indices
        mask = torch.zeros_like(self.mask_dofs).scatter(1, chosen, True)
        self.mask_dofs.copy_(torch.where(fire[:, None], mask, self.mask_dofs))
        upper = (self.mask_duration_min + (self.mask_duration_max - self.mask_duration_min) * curriculum).round().long()
        duration = (
            self.mask_duration_min + (ctx.rand.uniform_like(curriculum) * (upper - self.mask_duration_min + 1)).long()
        )
        self.mask_remaining.copy_(torch.where(fire, duration, self.mask_remaining))
        self.mask_active.logical_or_(fire)

    def reset(self, env_ids: torch.Tensor) -> None:
        for tensor in (
            self.processed_action,
            self.targets,
            self.targets_valid,
            self.mask_active,
            self.mask_remaining,
            self.mask_dofs,
        ):
            tensor[env_ids] = 0


@configclass(kw_only=True)
class SingleHandResidualEMAActionCfg(ActionCfg):
    history_length: int = 3  # Raw second differences need t, t-1 and t-2.
    command_name: str = "motion"
    scale: float = 0.5
    residual_clip: tuple[float, float] = (-0.6, 0.6)
    alpha: float = 0.5
    mask_prob: float = 0.06
    mask_num_dofs: int = 3
    mask_duration_min: int = 1
    mask_duration_max: int = 5

    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
        if self.actuators is None:
            raise ValueError("position actions require an actuator selection")
        return {"ctrl": self.actuators.write.ctrl}

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        return gym.spaces.Box(-np.inf, np.inf, (len(JOINT_NAMES),), dtype=np.float32)

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> SingleHandResidualEMAAction:
        motion = ctx.commands[self.command_name]
        if not isinstance(motion, SingleHandTrackingCommand):
            raise TypeError("motion command must be SingleHandTrackingCommand")
        if self.actuators is None or self.actuators.names != tuple(n + "_actuator" for n in JOINT_NAMES):
            raise ValueError("actuator route must match canonical 20-joint reference order")
        if not 0 <= self.alpha <= 1 or not 0 <= self.mask_prob <= 1 or self.scale <= 0:
            raise ValueError("invalid EMA/scale/mask probability")
        if not 1 <= self.mask_num_dofs <= 20 or not 1 <= self.mask_duration_min <= self.mask_duration_max:
            raise ValueError("invalid mask DoF count or duration")
        if self.residual_clip[0] > self.residual_clip[1]:
            raise ValueError("invalid residual clipping interval")
        n = ctx.num_envs
        bias = ctx.shared["encoder_bias"]
        if not isinstance(bias, torch.Tensor) or bias.shape != (n, len(JOINT_NAMES)):
            raise ValueError("encoder_bias must have one value per environment and canonical joint")
        return SingleHandResidualEMAAction(
            reference_joint_pos=motion.joint_pos,
            encoder_bias=bias,
            processed_action=torch.zeros(n, 20),
            targets=torch.zeros(n, 20),
            targets_valid=torch.zeros(n, dtype=torch.bool),
            mask_active=torch.zeros(n, dtype=torch.bool),
            mask_remaining=torch.zeros(n, dtype=torch.int64),
            mask_dofs=torch.zeros(n, 20, dtype=torch.bool),
            scale=self.scale,
            alpha=self.alpha,
            clip_low=self.residual_clip[0],
            clip_high=self.residual_clip[1],
            mask_prob=self.mask_prob,
            mask_num_dofs=self.mask_num_dofs,
            mask_duration_min=self.mask_duration_min,
            mask_duration_max=self.mask_duration_max,
        )
