# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Pen tracking terminations."""

from __future__ import annotations

import torch
from motrix_env_core.manager.context import ManagerContext

from wuji_mxlab.tasks.pen_spin.mdp.helpers import position_error, shaft_angle_error


def reference_end(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["motion"].reference_end


def object_position_error_exceeded(
    ctx: ManagerContext,
    threshold: float,
    *,
    object_pos: torch.Tensor,
    palm_pos: torch.Tensor,
    palm_quat: torch.Tensor,
) -> torch.Tensor:
    return (
        position_error(
            object_pos=object_pos,
            palm_pos=palm_pos,
            palm_quat=palm_quat,
            reference_pos=ctx.commands["motion"].object_pose[:, :3],
        )
        > threshold
    )


def object_shaft_direction_error_exceeded(
    ctx: ManagerContext,
    threshold: float,
    *,
    object_quat: torch.Tensor,
    palm_quat: torch.Tensor,
) -> torch.Tensor:
    return (
        shaft_angle_error(
            object_quat=object_quat, palm_quat=palm_quat, reference_quat=ctx.commands["motion"].object_pose[:, 3:]
        )
        >= threshold
    )
