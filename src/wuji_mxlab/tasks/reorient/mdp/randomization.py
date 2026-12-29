# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""World-fixed physics and surface randomization for cube reorientation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.shared import SharedData, SharedDataCfg
from motrix_env_core.sim.model import LinkInertiaQuery, ModelQuery, SimModelCompiler

from wuji_mxlab.assets.inertia import principal_frame


@dataclass(frozen=True)
class FixedPhysicsData(SharedData):
    """World-fixed values in the same target order as the startup writes."""

    kp: torch.Tensor
    damping: torch.Tensor
    friction: torch.Tensor
    mass: torch.Tensor
    com: torch.Tensor
    geom_sizes: torch.Tensor


def write_fixed_physics(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    sim_writes: Mapping[str, torch.Tensor],
    nominal_sizes: torch.Tensor,
) -> None:
    state = ctx.shared["physics"]
    sim_writes["com"].copy_(state.com)
    sim_writes["kp"].copy_(state.kp)
    sim_writes["damping"].copy_(state.damping)
    sim_writes["friction"].copy_(state.friction)
    if "mass" in sim_writes:
        sim_writes["mass"].copy_(state.mass)
    sim_writes["geom_sizes"].copy_(state.geom_sizes * nominal_sizes[None])


@configclass(kw_only=True)
class FixedPhysicsCfg(SharedDataCfg):
    """Sample world-fixed parameters once. Unit scales and zero offsets restore nominal values."""

    actuator_names: tuple[str, ...] = ()
    nominal_kp: tuple[float, ...] = ()
    nominal_damping: tuple[float, ...] = ()
    geom_names: tuple[str, ...] = ()
    nominal_friction: tuple[tuple[float, float, float], ...] = ()
    mass_links: tuple[str, ...] = ()
    nominal_mass: tuple[float, ...] = ()
    com_link: str = "cube"
    nominal_com: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size_geoms: tuple[str, ...] = ()
    size_scale_ranges: tuple[tuple[float, float], ...] = ()
    size_group_ids: tuple[int, ...] = ()
    kp_log_uniform_scale: tuple[float, float] = (1.0, 1.0)
    damping_log_uniform_scale: tuple[float, float] = (1.0, 1.0)
    sliding_friction_uniform_scale: tuple[float, float] = (1.0, 1.0)
    mass_uniform_scale: tuple[float, float] = (1.0, 1.0)
    com_uniform_offset: tuple[float, float] = (0.0, 0.0)

    def __call__(self, ctx: BuildContext) -> FixedPhysicsData:
        for names, baseline, label in (
            (self.actuator_names, self.nominal_kp, "kp"),
            (self.actuator_names, self.nominal_damping, "damping"),
            (self.geom_names, self.nominal_friction, "friction"),
            (self.mass_links, self.nominal_mass, "mass"),
        ):
            if len(names) != len(baseline) or len(set(names)) != len(names):
                raise ValueError(f"{label}: unique names and matching explicit baselines required")
        if "cube" in self.mass_links or self.com_link in self.mass_links:
            raise ValueError("Cube mass+inertia DR cannot be replaced by mass-only overrides")
        if len(self.size_geoms) != len(self.size_group_ids):
            raise ValueError("Geometry size targets must have aligned scale group ids")
        if any(not 0 <= group < len(self.size_scale_ranges) for group in self.size_group_ids):
            raise ValueError("Geometry size scale group out of range")
        if any(not 0 < low <= high for low, high in self.size_scale_ranges):
            raise ValueError("Geometry scale ranges must be positive and ordered")
        n = ctx.num_envs
        generator = torch.Generator(device="cpu").manual_seed(ctx.seed)

        def sample(shape: tuple[int, ...], bounds: tuple[float, float], *, log: bool = False) -> torch.Tensor:
            low, high = bounds
            u = torch.rand(shape, generator=generator, device="cpu")
            if low == high:
                return u.fill_(low)
            if log:
                return (math.log(low) + u * math.log(high / low)).exp()
            return low + u * (high - low)

        kp_scale = sample((n, len(self.actuator_names)), self.kp_log_uniform_scale, log=True)
        damping_scale = sample((n, len(self.actuator_names)), self.damping_log_uniform_scale, log=True)
        # Source friction DR scales sliding friction only, preserving spin/roll.
        friction_scale = sample((n, len(self.geom_names)), self.sliding_friction_uniform_scale)
        mass_scale = sample((n, len(self.mass_links)), self.mass_uniform_scale)
        friction = torch.tensor(self.nominal_friction, dtype=torch.float32).reshape(1, -1, 3).repeat(n, 1, 1)
        friction[:, :, 0].mul_(friction_scale)
        baseline_kp = torch.tensor(self.nominal_kp, dtype=torch.float32)
        baseline_damping = torch.tensor(self.nominal_damping, dtype=torch.float32)
        baseline_mass = torch.tensor(self.nominal_mass, dtype=torch.float32)
        if not all(torch.isfinite(x).all() and (x >= 0).all() for x in (baseline_kp, baseline_damping, friction)):
            raise ValueError("Finite nonnegative gain/friction baselines required")
        if not torch.isfinite(baseline_mass).all() or not (baseline_mass > 0).all():
            raise ValueError("Finite positive mass baselines required")
        com = torch.tensor(self.nominal_com, dtype=torch.float32).reshape(1, 1, 3)
        if not torch.isfinite(com).all():
            raise ValueError("Finite COM baseline required")
        com_values = com + sample((n, 1, 3), self.com_uniform_offset)
        sizes = torch.empty((n, 0, 3))
        if self.size_geoms:
            group_scales = torch.stack([sample((n,), bounds) for bounds in self.size_scale_ranges], dim=1)
            sizes = group_scales[:, self.size_group_ids, None]
        return FixedPhysicsData(
            kp=baseline_kp * kp_scale,
            damping=baseline_damping * damping_scale,
            friction=friction,
            mass=baseline_mass * mass_scale,
            com=com_values,
            geom_sizes=sizes,
        )


@dataclass(frozen=True)
class PrincipalFrameQuery(ModelQuery[torch.Tensor]):
    """Nominal moments followed by their link-local principal frame (xyzw)."""

    nominal: LinkInertiaQuery

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        packed = self.nominal.compile_with(compiler).double()
        matrix = packed[:, [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
        return torch.cat(principal_frame(matrix), dim=-1).float()


def write_dynamics(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    mass: torch.Tensor,
    moments: torch.Tensor,
    axes: torch.Tensor,
    inertia_scale_range: tuple[float, float],
    armature: torch.Tensor,
    nominal_mass: torch.Tensor,
    nominal_frame: torch.Tensor,
    nominal_armature: torch.Tensor,
) -> None:
    state = ctx.shared["dynamics"]
    scales = state.mass_scale
    mass.copy_(nominal_mass * scales)
    axes.copy_(nominal_frame[:, 3:])
    # MotrixSim rejects nonphysical principal moments. Redraw only invalid triples at startup.
    lo, hi = inertia_scale_range
    nominal = nominal_frame[:-1, :3]
    hand = moments[:, :-1]
    hand.copy_(nominal * (lo + (hi - lo) * ctx.rand.uniform_like(hand)))
    for _ in range(256):
        invalid = 2 * hand.amax(-1) >= hand.sum(-1)
        if not invalid.any():
            break
        retry = nominal.expand_as(hand)[invalid]
        hand[invalid] = retry * (lo + (hi - lo) * ctx.rand.uniform_like(retry))
    else:
        raise ValueError("Unable to sample physical Hand2 moments; check nominal inertias and inertia_scale_range.")
    # Cube is last: its mass and all moments share a draw independent of size.
    moments[:, -1].copy_(nominal_frame[-1, :3] * scales[:, -1:])
    armature.copy_(nominal_armature * state.armature_scale)


@dataclass(frozen=True)
class DynamicsScales(SharedData):
    mass_scale: torch.Tensor
    armature_scale: torch.Tensor


@configclass(kw_only=True)
class DynamicsScalesCfg(SharedDataCfg):
    hand_count: int
    joint_count: int
    hand_mass_uniform_scale: tuple[float, float]
    cube_mass_uniform_scale: tuple[float, float]
    armature_uniform_scale: tuple[float, float]
    seed_offset: int

    def __call__(self, ctx: BuildContext) -> DynamicsScales:
        rng = torch.Generator().manual_seed(ctx.seed + self.seed_offset)
        mass = torch.empty(ctx.num_envs, self.hand_count + 1)
        mass[:, :-1].uniform_(*self.hand_mass_uniform_scale, generator=rng)
        mass[:, -1].uniform_(*self.cube_mass_uniform_scale, generator=rng)
        return DynamicsScales(
            mass_scale=mass,
            armature_scale=torch.empty(ctx.num_envs, self.joint_count).uniform_(
                *self.armature_uniform_scale, generator=rng
            ),
        )


def jitter_surface_poses(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    poses: torch.Tensor,
    nominal_pose: torch.Tensor,
    max_offset: float,
) -> None:
    # Reset writes are compact. Jitter is fresh each reset and never accumulates.
    poses.copy_(nominal_pose)
    xyz = poses[..., :3]
    xyz.add_((ctx.rand.uniform_like(xyz) * 2 - 1) * max_offset)


def write_surfaces(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    response: torch.Tensor,
    nominal_response: torch.Tensor,
    impedance: torch.Tensor,
    nominal_impedance: torch.Tensor,
) -> None:
    selected = ctx.shared["surfaces"]
    # Unlike PenSpin, the source scales time constant and damping directly.
    response.copy_(nominal_response * selected[..., :2])
    impedance.copy_(nominal_impedance)
    impedance[..., 2] *= selected[..., 2]
    impedance[..., 0] *= selected[..., 3]


@configclass(kw_only=True)
class SurfaceScalesCfg(SharedDataCfg):
    """One uniform draw per world/group for time constant, damping, width and dmin."""

    group_ids: tuple[int, ...]
    lower: tuple[tuple[float, float, float, float], ...]
    upper: tuple[tuple[float, float, float, float], ...]
    seed_offset: int

    def __call__(self, ctx: BuildContext) -> torch.Tensor:
        rng = torch.Generator().manual_seed(ctx.seed + self.seed_offset)
        low, high = torch.tensor(self.lower), torch.tensor(self.upper)
        draws = low + torch.rand((ctx.num_envs, *low.shape), generator=rng) * (high - low)
        return draws[:, self.group_ids]
