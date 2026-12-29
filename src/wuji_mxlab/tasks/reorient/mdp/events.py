# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Simulator resets and interval velocity disturbances for cube reorientation."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.math.quaternion import mul

from wuji_mxlab.utils.curriculum import linear_progress


def update_reference_cube(ctx: ManagerContext, env_ids: torch.Tensor, *, rotation: torch.Tensor) -> None:
    """Show the target used by this action, or the newly reset goal. Position stays fixed in MJCF."""
    rotation[:, 0].copy_(ctx.commands["reorient"].goal_quat_w[env_ids])


def reset_mount(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    nominal: torch.Tensor,
    pitch_range: tuple[float, float],
    rotation: torch.Tensor,
) -> None:
    """The mount root is the pivot: left-multiply by a world-Y rotation, without translation."""
    lo, hi = pitch_range
    half = (lo + (hi - lo) * ctx.rand.uniform((env_ids.numel(),), device=env_ids.device)) * 0.5
    zero = torch.zeros_like(half)
    delta = torch.stack((zero, half.sin(), zero, half.cos()), dim=-1)
    rotation.copy_(mul(delta, nominal))


def reset_hand(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    default: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    offset_lower: torch.Tensor,
    offset_upper: torch.Tensor,
    *,
    sim_writes: Mapping[str, torch.Tensor],
) -> None:
    """Gather no global rows into compact writes; env_ids only determines K."""
    noise = ctx.rand.uniform((env_ids.numel(), default.numel()), device=env_ids.device)
    positions = default + offset_lower + noise * (offset_upper - offset_lower)
    sim_writes["position"].copy_(positions.clamp(lower, upper))
    sim_writes["velocity"].zero_()


def reset_cube(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    spawn: torch.Tensor,
    position_noise: float,
    *,
    sim_writes: Mapping[str, torch.Tensor],
) -> None:
    count = env_ids.numel()
    noise = ctx.rand.uniform((count, 3), device=env_ids.device)
    sim_writes["position"][:, 0].copy_(spawn + (noise * 2.0 - 1.0) * position_noise)
    # Shoemake sampling on SO(3), backend quaternion convention xyzw.
    u = ctx.rand.uniform((count, 3), device=env_ids.device)
    a = torch.sqrt(1.0 - u[:, 0])
    b = torch.sqrt(u[:, 0])
    rotation = torch.stack(
        (
            a * torch.sin(2.0 * torch.pi * u[:, 1]),
            a * torch.cos(2.0 * torch.pi * u[:, 1]),
            b * torch.sin(2.0 * torch.pi * u[:, 2]),
            b * torch.cos(2.0 * torch.pi * u[:, 2]),
        ),
        dim=-1,
    )
    sim_writes["rotation"][:, 0].copy_(rotation)
    sim_writes["linear_velocity"].zero_()
    sim_writes["angular_velocity"].zero_()


def reset_disturbance(ctx: ManagerContext, env_ids: torch.Tensor) -> None:
    state = ctx.shared["disturbance"]
    state.direction[env_ids] = 0.0
    state.velocity[env_ids] = 0.0


def apply_object_disturbance(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    warmup_time_s: float,
    min_speed: float,
    max_speed: float,
    velocity: torch.Tensor,
    object_linvel: torch.Tensor,
) -> None:
    """Write absolute compact velocities from the previous endpoint plus delta-v."""
    state = ctx.shared["disturbance"]
    velocity[:, 0].copy_(object_linvel[env_ids])
    # Scheduled events clear the cache even while the episode is warming up.
    reset_disturbance(ctx, env_ids)
    active = ctx.episode_steps[env_ids] * ctx.dt >= warmup_time_s
    active_ids = env_ids[active]
    if active_ids.numel() == 0:
        return
    progress = linear_progress(ctx.common_steps, *state.ramp_steps)
    maximum = min_speed + (max_speed - min_speed) * progress * state.adaptive_scale
    # Uniform sphere sampling has the same direction law as normalized Gaussian
    # draws, using the framework's explicit uniform random capability.
    samples = ctx.rand.uniform((active_ids.numel(), 3), device=velocity.device, dtype=velocity.dtype)
    z = samples[:, 0] * 2.0 - 1.0
    phi = samples[:, 1] * (2.0 * math.pi)
    radius = (1.0 - z.square()).clamp_min(0.0).sqrt()
    direction = torch.stack((radius * phi.cos(), radius * phi.sin(), z), dim=-1)
    speed = min_speed + samples[:, 2:3] * (maximum - min_speed)
    delta_v = direction * speed
    state.direction[active_ids] = direction
    state.velocity[active_ids, :3] = delta_v
    velocity[active, 0] += delta_v
