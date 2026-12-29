# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Hand2 position-target actions and their configuration."""

from __future__ import annotations

import math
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

_BIAS_SEED_OFFSET = 0xB1A5


def warmup_steps(warmup_time_s: float, step_dt: float) -> int:
    """Exact source control-step count (0.4 s at 50 Hz is twenty steps)."""
    if step_dt <= 0.0:
        raise ValueError("step_dt must be positive")
    return max(0, math.ceil(warmup_time_s / step_dt - 1e-9))


@dataclass(frozen=True)
class JointPositionOffsetEMAAction(ActionTerm):
    default_joint_pos: torch.Tensor
    lower_limits: torch.Tensor
    upper_limits: torch.Tensor
    processed_action: torch.Tensor
    target_delta: torch.Tensor
    action_scale: float
    ema_alpha: float
    warmup_step_count: int
    encoder_bias: torch.Tensor

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        target = self.default_joint_pos + actions.clamp(-1.0, 1.0) * self.action_scale
        target = torch.maximum(torch.minimum(target, self.upper_limits), self.lower_limits)
        smoothed = self.ema_alpha * target + (1.0 - self.ema_alpha) * self.processed_action
        next_target = torch.where(
            (ctx.episode_steps < self.warmup_step_count)[:, None], self.default_joint_pos, smoothed
        )
        delta = (next_target - self.processed_action).abs().mean(-1)
        self.target_delta.copy_(torch.where(ctx.episode_steps > 0, delta, 0.0))
        self.processed_action.copy_(next_target)
        self.sim["ctrl"].copy_(self.processed_action - self.encoder_bias)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.processed_action[env_ids] = self.default_joint_pos


@configclass(kw_only=True)
class JointPositionOffsetEMAActionCfg(ActionCfg):
    """Vectors are explicitly in the configured actuator route order.

    Pass *soft* limits (not hard joint limits) to reproduce the source recipe.
    This action owns its fixed startup encoder bias, sampled once from the
    local CPU RNG seed ``ctx.seed + 0xB1A5``. Episode resets never resample it.
    Raw-history recording, routing controls and stepping remain framework-owned.
    """

    default_joint_pos: tuple[float, ...] = ()
    lower_limits: tuple[float, ...] = ()
    upper_limits: tuple[float, ...] = ()
    action_scale: float = 0.5
    ema_alpha: float = 0.40
    warmup_time_s: float = 0.4
    encoder_bias_range: tuple[float, float] = (0.0, 0.0)

    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
        if self.actuators is None:
            raise ValueError("position actions require an actuator selection")
        return {"ctrl_range": self.actuators.default_range, "ctrl": self.actuators.write.ctrl}

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        size = model["ctrl_range"].shape[0]
        if size != len(self.default_joint_pos):
            raise ValueError("position vectors must match the routed actuators")
        return gym.spaces.Box(-1.0, 1.0, (size,), dtype=np.float32)

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> JointPositionOffsetEMAAction:
        size = len(self.default_joint_pos)
        if size == 0 or len(self.lower_limits) != size or len(self.upper_limits) != size:
            raise ValueError("default_joint_pos and soft limits must have the same nonzero length")
        if not 0.0 <= self.ema_alpha <= 1.0 or self.action_scale <= 0.0:
            raise ValueError("ema_alpha must be in [0,1] and action_scale must be positive")
        default = torch.tensor(self.default_joint_pos, dtype=torch.float32)
        lower = torch.tensor(self.lower_limits, dtype=torch.float32)
        upper = torch.tensor(self.upper_limits, dtype=torch.float32)
        if not bool(torch.isfinite(torch.stack((default, lower, upper))).all()):
            raise ValueError("position vectors must be finite")
        if bool(((lower > default) | (default > upper)).any()):
            raise ValueError("default pose must lie within soft limits")
        if (
            not all(math.isfinite(v) for v in self.encoder_bias_range)
            or self.encoder_bias_range[0] > self.encoder_bias_range[1]
        ):
            raise ValueError("encoder_bias_range must be finite and ordered")
        low, high = self.encoder_bias_range
        if low == high:
            encoder_bias = torch.full((ctx.num_envs, size), low, dtype=torch.float32)
        else:
            bias_rng = torch.Generator(device="cpu").manual_seed(ctx.seed + _BIAS_SEED_OFFSET)
            encoder_bias = torch.empty(ctx.num_envs, size).uniform_(low, high, generator=bias_rng)
        return JointPositionOffsetEMAAction(
            default_joint_pos=default,
            lower_limits=lower,
            upper_limits=upper,
            target_delta=torch.zeros(ctx.num_envs),
            processed_action=default.expand(ctx.num_envs, -1).clone(),
            action_scale=self.action_scale,
            ema_alpha=self.ema_alpha,
            warmup_step_count=warmup_steps(self.warmup_time_s, ctx.cfg.ctrl_dt),
            encoder_bias=encoder_bias,
        )
