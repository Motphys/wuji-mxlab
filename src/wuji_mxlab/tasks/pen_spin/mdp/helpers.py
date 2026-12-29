# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Pen tracking helpers."""

from __future__ import annotations

import math

import torch
from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.math.quaternion import inverse, mul, rotate_inverse, rotate_vector


def object_pose_wrist_local(
    *,
    object_pos: torch.Tensor,
    object_quat: torch.Tensor,
    palm_pos: torch.Tensor,
    palm_quat: torch.Tensor,
) -> torch.Tensor:
    return torch.cat((rotate_inverse(palm_quat, object_pos - palm_pos), mul(inverse(palm_quat), object_quat)), -1)


def position_error(
    *, object_pos: torch.Tensor, palm_pos: torch.Tensor, palm_quat: torch.Tensor, reference_pos: torch.Tensor
) -> torch.Tensor:
    """Per-environment distance in metres to the palm-local reference."""
    current = rotate_inverse(palm_quat, object_pos - palm_pos)
    return torch.linalg.vector_norm(current - reference_pos, dim=-1)


def shaft_angle_error(
    *, object_quat: torch.Tensor, palm_quat: torch.Tensor, reference_quat: torch.Tensor
) -> torch.Tensor:
    """Angle in radians between directed local X axes, ignoring roll about the shaft."""
    current = mul(inverse(palm_quat), object_quat)
    shaft = torch.zeros_like(current[:, :3])
    shaft[:, 0] = 1
    cosine = (rotate_vector(current, shaft) * rotate_vector(reference_quat, shaft)).sum(-1)
    return torch.acos(cosine.clamp(-1, 1))


def world_points_to_wrist_local(
    *, link_pos: torch.Tensor, palm_pos: torch.Tensor, palm_quat: torch.Tensor
) -> torch.Tensor:
    return rotate_inverse(palm_quat[:, None, :], link_pos - palm_pos[:, None, :])


def _uniform(ctx: ManagerContext, like: torch.Tensor, bounds: tuple[float, float]) -> torch.Tensor:
    return bounds[0] + ctx.rand.uniform_like(like) * (bounds[1] - bounds[0])


def _rotation_noise(ctx: ManagerContext, like: torch.Tensor, bounds: tuple[float, float]) -> torch.Tensor:
    u = ctx.rand.uniform_like(like[..., :3]).clamp(1e-07, 1 - 1e-07)
    axis = math.sqrt(2.0) * torch.erfinv(2 * u - 1)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-06)
    angle = _uniform(ctx, like[..., :1], bounds)
    return torch.cat((axis * torch.sin(angle / 2), torch.cos(angle / 2)), -1)
