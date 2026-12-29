# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Control-step schedule shared by pen resets, action masking and external forces."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.shared import SharedData, SharedDataCfg

from wuji_mxlab.utils.curriculum import linear_progress, ramp_bounds


@dataclass(frozen=True, slots=True)
class DisturbanceSchedule(SharedData):
    """Static control-step thresholds shared by action masking, pose resets and wrenches."""

    warmup_steps: float
    full_strength_steps: float
    initial_control_steps: int

    def strength(self, common_steps: torch.Tensor) -> torch.Tensor:
        return linear_progress(common_steps + self.initial_control_steps, self.warmup_steps, self.full_strength_steps)


@configclass(kw_only=True)
class DisturbanceScheduleCfg(SharedDataCfg):
    warmup_frac: float = 0.1
    full_frac: float = 0.6
    initial_control_steps: int = 0

    def __call__(self, ctx: BuildContext) -> DisturbanceSchedule:
        if type(self.initial_control_steps) is not int or self.initial_control_steps < 0:
            raise ValueError("initial_control_steps must be a nonnegative integer")
        start, end = ramp_bounds(ctx.cfg.max_common_steps, self.warmup_frac, self.full_frac)
        return DisturbanceSchedule(start, end, self.initial_control_steps)
