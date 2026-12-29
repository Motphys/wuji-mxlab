# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Reorient tensor math. All runtime quaternions are MotrixLab ``xyzw``."""

from __future__ import annotations

import math

import torch
from motrix_env_core.math.quaternion import conjugate, mul


def quat_error_magnitude(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Shortest SO(3) angular distance, invariant to quaternion sign."""
    delta = mul(lhs, conjugate(rhs))
    return 2.0 * torch.atan2(torch.linalg.vector_norm(delta[..., :3], dim=-1), delta[..., 3].abs())


def random_quat_from_uniform(samples: torch.Tensor) -> torch.Tensor:
    """Shoemake sampling from ``(..., 3)`` uniform variates, in xyzw.

    This is the source Hand2 sampler with its wxyz result explicitly reordered,
    not a reinterpretation of its components.
    """
    u1, u2, u3 = samples.unbind(-1)
    sqrt1, sqrt_u1 = torch.sqrt(1.0 - u1), torch.sqrt(u1)
    a, b = 2.0 * math.pi * u2, 2.0 * math.pi * u3
    return torch.stack(
        (sqrt1 * torch.cos(a), sqrt_u1 * torch.sin(b), sqrt_u1 * torch.cos(b), sqrt1 * torch.sin(a)), dim=-1
    )
