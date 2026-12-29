# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Palm-frame grasp bounds and per-transition escape state."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.shared import SharedData, SharedDataCfg
from motrix_env_core.math.quaternion import conjugate, rotate_vector


@dataclass(frozen=True, slots=True)
class CageState(SharedData):
    counter: torch.Tensor
    outside: torch.Tensor
    max_outside_steps: int

    @property
    def progress(self) -> torch.Tensor:
        return self.counter / self.max_outside_steps


@configclass(kw_only=True)
class CageStateCfg(SharedDataCfg):
    max_outside_steps: int = 25

    def __call__(self, ctx: BuildContext) -> CageState:
        if self.max_outside_steps < 1:
            raise ValueError("max_outside_steps must be positive")
        return CageState(
            counter=torch.zeros(ctx.num_envs),
            outside=torch.zeros(ctx.num_envs, dtype=torch.bool),
            max_outside_steps=self.max_outside_steps,
        )


def palm_bounds(hand: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce the small fixed link axis with elementwise operations over N lanes.

    Avoid an Inductor inner OpenMP reduction team for each environment. The
    fixed link loop is unrolled at compile time; vectorization/parallelization
    stays on the large environment axis. Never iterate over environment rows.
    """
    lower = upper = hand[:, 0]
    for link in range(1, hand.shape[1]):
        lower = torch.minimum(lower, hand[:, link])
        upper = torch.maximum(upper, hand[:, link])
    return (lower, upper)


def update_cage(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    palm_pos: torch.Tensor,
    palm_quat: torch.Tensor,
    hand_pos: torch.Tensor,
    object_pos: torch.Tensor,
) -> None:
    """Update all lanes once from the refreshed physics snapshot."""
    cage = ctx.shared["cage"]
    inverse = conjugate(palm_quat)
    hand = rotate_vector(inverse[:, None].expand(-1, hand_pos.shape[1], -1), hand_pos - palm_pos[:, None])
    cube = rotate_vector(inverse, object_pos - palm_pos)
    lower, upper = palm_bounds(hand)
    lo = lower - 0.01
    hi = upper + 0.01
    hi[:, 1] += 0.02
    cage.outside.copy_((torch.relu(lo - cube) + torch.relu(cube - hi)).sum(dim=-1) > 0.0)
    counter = torch.where(cage.outside, cage.counter + 1.0, (cage.counter - 0.5).clamp_min(0.0))
    cage.counter.copy_(counter.clamp_max(1.5 * cage.max_outside_steps))


def reset_cage(ctx: ManagerContext, env_ids: torch.Tensor) -> None:
    cage = ctx.shared["cage"]
    cage.counter[env_ids] = 0.0
    cage.outside[env_ids] = False
