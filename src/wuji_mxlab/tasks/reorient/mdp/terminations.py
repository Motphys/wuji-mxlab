# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Grasp escape and nonfinite-state termination terms."""

from __future__ import annotations

import torch
from motrix_env_core.manager.context import ManagerContext


def cage_drop(ctx: ManagerContext) -> torch.Tensor:
    cage = ctx.shared["cage"]
    return cage.counter >= cage.max_outside_steps


def nonfinite_state(
    ctx: ManagerContext, *, joint_pos: torch.Tensor, object_pos: torch.Tensor, object_quat: torch.Tensor
) -> torch.Tensor:
    return ~(
        torch.isfinite(joint_pos).all(dim=-1)
        & torch.isfinite(object_pos).all(dim=-1)
        & torch.isfinite(object_quat).all(dim=-1)
    )
