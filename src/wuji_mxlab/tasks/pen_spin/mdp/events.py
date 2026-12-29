# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Reference resets and external disturbances for the pen and fingertips."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg, EventMode, EventRuntime, EventTerm
from motrix_env_core.math.quaternion import mul, rotate_inverse, rotate_vector
from motrix_env_core.sim.selection.link import LinkSelector

from wuji_mxlab.tasks.pen_spin.mdp.randomization import unpack_inertia


def update_reference_pen(
    ctx: ManagerContext, env_ids: torch.Tensor, *, position: torch.Tensor, rotation: torch.Tensor
) -> None:
    """Show the action's reference on step, and the new start pose on reset."""
    pose = ctx.commands["motion"].object_pose_w[env_ids]
    position[:, 0].copy_(pose[:, :3])
    rotation[:, 0].copy_(pose[:, 3:])


def reset_offsets(
    axial_slide_range_m: tuple[float, float] | None = (-0.02, 0.02),
    roll_range_deg: tuple[float, float] | None = (-20.0, 20.0),
) -> torch.Tensor:
    """Pack lower bounds and spans once. Only disabled ranges skip the random draw."""
    if axial_slide_range_m is None and roll_range_deg is None:
        return torch.empty(0, 2)
    if axial_slide_range_m is None or roll_range_deg is None:
        raise ValueError("reset slide and roll ranges must be specified together")
    for bounds in (axial_slide_range_m, roll_range_deg):
        if not all(math.isfinite(value) for value in bounds) or bounds[0] > bounds[1]:
            raise ValueError("reset perturbation ranges must be finite and ordered")
    lo, hi = axial_slide_range_m
    roll_lo, roll_hi = map(math.radians, roll_range_deg)
    return torch.tensor([[lo, roll_lo], [hi - lo, roll_hi - roll_lo]], dtype=torch.float32)


def reset_to_reference_state(
    ctx: ManagerContext, env_ids: torch.Tensor, writes: Mapping[str, torch.Tensor], offsets: torch.Tensor
) -> None:
    """Apply the selected motion frames, sliding along the world shaft and rolling about local X."""
    motion = ctx.commands["motion"]
    pose = motion.object_pose_w[env_ids]
    position, rotation = pose[:, :3], pose[:, 3:]
    if offsets.numel():
        lower, span = offsets.unbind()
        draws = ctx.rand.uniform_like(pose[:, :2])
        strength = ctx.shared["disturbance_schedule"].strength(ctx.common_steps)
        slide, roll = ((lower + draws * span) * strength).split(1, dim=-1)
        shaft = torch.zeros_like(position)
        shaft[:, 0] = 1
        position = position + rotate_vector(rotation, shaft * slide)
        roll_quat = torch.cat((shaft * torch.sin(roll / 2), torch.cos(roll / 2)), -1)
        rotation = mul(rotation, roll_quat)
    writes["joint_position"].copy_(motion.joint_pos[env_ids])
    writes["joint_velocity"].copy_(motion.joint_vel[env_ids])
    writes["position"][:, 0].copy_(position)
    writes["rotation"][:, 0].copy_(rotation)
    writes["linear_velocity"][:, 0].copy_(motion.object_linvel_w[env_ids])
    writes["angular_velocity"][:, 0].copy_(motion.object_angvel_w[env_ids])


def _direction(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Uniform solid angle via uniform height and azimuth."""
    z = 2 * u - 1
    r = (1 - z.square()).clamp_min(0).sqrt()
    phi = math.tau * v
    return torch.stack((r * phi.cos(), r * phi.sin(), z), dim=-1)


def _gravity(ctx: BuildContext) -> float:
    gravity = ctx.cfg.sim.gravity
    return 9.81 if gravity is None else math.hypot(*gravity)


@dataclass(frozen=True, slots=True)
class PenDisturbance(EventRuntime):
    """One decaying world-frame pulse per pen, with a dynamic axial torque limit."""

    wrench: torch.Tensor
    shaft_axis: torch.Tensor
    active: torch.Tensor
    time_left: torch.Tensor
    decay: torch.Tensor
    gravity: float

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        self.wrench[env_ids] = 0.0
        self.active[env_ids] = False
        self.time_left[env_ids] = 0.0
        self.decay[env_ids] = 1.0

    def update(
        self,
        ctx: ManagerContext,
        env_ids: torch.Tensor,
        *,
        mass: torch.Tensor,
        inertia: torch.Tensor,
        quat: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        strength = ctx.shared["disturbance_schedule"].strength(ctx.common_steps)
        angular_accel = 375.0 * strength
        ready = ctx.episode_steps * ctx.dt >= 1.0
        left = self.time_left - ready * ctx.dt
        switch = ready & (left <= 0)
        fire = switch & ~self.active
        active = self.active ^ switch

        # Fixed-shape candidates keep the step graph independent of the number of firing lanes.
        u, v, magnitude, a, b, phase = ctx.rand.uniform_like(self.wrench).unbind(-1)
        multiplier = 1 + magnitude
        force = _direction(u, v) * (multiplier * strength * self.gravity * mass).unsqueeze(-1)
        # The effective link-local COM tensor already includes the orientation of the principal axes.
        alpha = _direction(a, b) * (multiplier * angular_accel / 2.0).unsqueeze(-1)
        torque_local = torch.bmm(unpack_inertia(inertia), rotate_inverse(quat, alpha).unsqueeze(-1)).squeeze(-1)
        pulse = torch.cat((force, rotate_vector(quat, torque_local)), dim=-1)
        decayed = self.wrench * self.decay.unsqueeze(-1)
        held = torch.where(fire.unsqueeze(-1), pulse, decayed)
        self.wrench.copy_(torch.where(active.unsqueeze(-1), held, 0.0))
        duration = 0.2 + 0.2 * phase
        silence = 0.5 + 0.7 * phase
        self.time_left.copy_(torch.where(switch, torch.where(fire, duration, silence), left))
        self.active.copy_(active)
        decay = 0.02 ** (ctx.dt / duration.clamp_min(ctx.dt))
        self.decay.copy_(torch.where(fire, decay, self.decay))
        # The pen's principal axes are link-aligned after dimension DR; Ixx is axial.
        # Reproject each tick, but keep the decaying world-frame pulse unclipped.
        shaft = rotate_vector(quat, self.shaft_axis)
        torque = self.wrench[:, 3:]
        along = (torque * shaft).sum(-1, keepdim=True)
        limit = inertia[:, :1] * angular_accel
        output[:, :3].copy_(self.wrench[:, :3])
        output[:, 3:].copy_(torque + (along.clamp(-limit, limit) - along) * shaft)


@configclass(kw_only=True)
class PenDisturbanceCfg(EventCfg):
    pen: LinkSelector
    mode: EventMode = "step"

    def __call__(self, ctx: BuildContext) -> EventTerm:
        n = ctx.num_envs
        runtime = PenDisturbance(
            wrench=torch.zeros(n, 6),
            shaft_axis=torch.tensor([1.0, 0.0, 0.0]),
            active=torch.zeros(n, dtype=torch.bool),
            time_left=torch.zeros(n),
            decay=torch.ones(n),
            gravity=_gravity(ctx),
        )
        return EventTerm(
            runtime,
            mode=self.mode,
            reset_mode="sim_reset",
            kwargs={
                "mass": self.pen.mass,
                "inertia": self.pen.inertia,
                "quat": self.pen.quaternion,
                "output": self.pen.write.external_wrench,
            },
        )


@dataclass(frozen=True, slots=True)
class FingertipDisturbance(EventRuntime):
    """Independent per-finger bumps with staggered cooldowns."""

    wrench: torch.Tensor
    active: torch.Tensor
    time_left: torch.Tensor
    radius: torch.Tensor
    force_scale: torch.Tensor
    gravity: float

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        self.wrench[env_ids] = 0.0
        self.active[env_ids] = False
        self.time_left[env_ids] = ctx.rand.uniform_like(self.time_left[env_ids]) * 1.5

    def update(self, ctx: ManagerContext, env_ids: torch.Tensor, *, mass: torch.Tensor, output: torch.Tensor) -> None:
        strength = ctx.shared["disturbance_schedule"].strength(ctx.common_steps)
        u, v, magnitude, a, b, radius, phase = ctx.rand.uniform((*mass.shape, 7), device=mass.device).unbind(-1)
        left = self.time_left - ctx.dt
        expired = self.active & (left <= 0)
        # The source advances newly started cooldowns on this same control tick.
        left = torch.where(expired, 0.5 + phase - ctx.dt, left)
        continuing = self.active & ~expired
        fire = ~continuing & (left <= 0)
        amplitude = magnitude * 4.0 * strength * self.gravity * mass * self.force_scale
        force = _direction(u, v) * amplitude.unsqueeze(-1)
        # A uniform ball is rotation invariant. Draw directly in world space about the effective COM.
        offset = _direction(a, b) * (radius.pow(1.0 / 3.0) * self.radius).unsqueeze(-1)
        pulse = torch.cat((force, torch.linalg.cross(offset, force)), dim=-1)
        held = torch.where(continuing.unsqueeze(-1), self.wrench, 0.0)
        self.wrench.copy_(torch.where(fire.unsqueeze(-1), pulse, held))
        self.time_left.copy_(torch.where(fire, 0.1 + 0.2 * phase, left))
        self.active.copy_(continuing | fire)
        output.copy_(self.wrench)


@configclass(kw_only=True)
class FingertipDisturbanceCfg(EventCfg):
    """Link4 bounding radii in metres, thumb first."""

    tips: LinkSelector
    tip_radii: tuple[float, float, float, float, float]
    mode: EventMode = "step"

    def __call__(self, ctx: BuildContext) -> EventTerm:
        n = ctx.num_envs
        runtime = FingertipDisturbance(
            wrench=torch.zeros(n, 5, 6),
            active=torch.zeros(n, 5, dtype=torch.bool),
            time_left=torch.zeros(n, 5),
            radius=torch.tensor(self.tip_radii) * 0.9,
            force_scale=torch.tensor([2.8, 1.6, 1.6, 1.6, 1.6]),
            gravity=_gravity(ctx),
        )
        return EventTerm(
            runtime,
            mode=self.mode,
            reset_mode="sim_reset",
            kwargs={"mass": self.tips.mass, "output": self.tips.write.external_wrench},
        )
