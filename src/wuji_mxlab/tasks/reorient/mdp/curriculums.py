# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Control-step and adaptive episode schedules for cube disturbances."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.shared import SharedData, SharedDataCfg

from wuji_mxlab.utils.curriculum import ramp_bounds


@dataclass(frozen=True)
class DisturbanceState(SharedData):
    direction: torch.Tensor
    velocity: torch.Tensor  # Critic layout: linear delta-v followed by three zeros.
    adaptive_scale: torch.Tensor  # One curriculum value shared across all lanes.
    min_adaptive_scale: float
    target_steps: int
    ramp_steps: tuple[float, float]


@configclass(kw_only=True)
class DisturbanceCfg(SharedDataCfg):
    warmup_frac: float = 0.05
    full_frac: float = 0.60
    adaptive_target_steps: int = 2000
    min_adaptive_scale: float = 0.05

    def __call__(self, ctx: BuildContext) -> DisturbanceState:
        if self.adaptive_target_steps <= 0:
            raise ValueError("Positive adaptive curriculum budget required")
        if not 0 <= self.min_adaptive_scale <= 1:
            raise ValueError("min_adaptive_scale must lie in [0, 1]")
        return DisturbanceState(
            direction=torch.zeros(ctx.num_envs, 3),
            velocity=torch.zeros(ctx.num_envs, 6),
            adaptive_scale=torch.tensor(self.min_adaptive_scale, dtype=torch.float32),
            min_adaptive_scale=self.min_adaptive_scale,
            target_steps=self.adaptive_target_steps,
            ramp_steps=ramp_bounds(ctx.cfg.max_common_steps, self.warmup_frac, self.full_frac),
        )


def update_disturbance_curriculum(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    survival_increment: float,
    early_drop_penalty: float,
) -> None:
    """Fold completed episodes into the shared scale before simulator reset."""
    state = ctx.shared["disturbance"]
    steps = ctx.episode_steps[env_ids].float()
    reached = steps >= state.target_steps
    progress = (steps / state.target_steps).clamp(0.0, 1.0)
    early_drop = ctx.terminated[env_ids].reshape(-1) & ~reached & (steps > 0)
    delta = reached.float() * survival_increment - early_drop.float() * (1.0 - progress) * early_drop_penalty
    state.adaptive_scale.copy_(
        (state.adaptive_scale + delta.sum() / ctx.episode_steps.shape[0]).clamp(state.min_adaptive_scale, 1.0)
    )
