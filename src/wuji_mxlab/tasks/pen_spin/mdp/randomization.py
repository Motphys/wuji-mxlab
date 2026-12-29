# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""World-fixed pen and hand physics randomization."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.shared import SharedData, SharedDataCfg

from wuji_mxlab.assets.inertia import principal_frame
from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES, LINK_NAMES
from wuji_mxlab.tasks.pen_spin.sensors import PEN_CONTACT_GEOMS


@configclass(kw_only=True)
class EncoderBiasCfg(SharedDataCfg):
    """Sample one startup offset per environment in canonical joint order."""

    bias_range: tuple[float, float] = (0.0, 0.0)

    def __call__(self, ctx: BuildContext) -> torch.Tensor:
        low, high = self.bias_range
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            raise ValueError("encoder bias range must be finite and ordered")
        generator = torch.Generator(device="cpu").manual_seed(ctx.seed)
        return torch.rand(ctx.num_envs, len(JOINT_NAMES), generator=generator) * (high - low) + low


@dataclass(frozen=True)
class PenPhysics(SharedData):
    kp: torch.Tensor
    damping: torch.Tensor
    friction: torch.Tensor
    com: torch.Tensor
    armature_scale: torch.Tensor
    effort_scale: torch.Tensor
    radius: torch.Tensor
    length: torch.Tensor
    mass_scale: torch.Tensor
    alpha: torch.Tensor
    stretch: torch.Tensor


@configclass(kw_only=True)
class PenPhysicsCfg(SharedDataCfg):
    """World-fixed samples shared by startup writers in training and play."""

    nominal_kp: tuple[float, ...]
    nominal_damping: tuple[float, ...]
    nominal_friction: tuple[float, float, float]
    nominal_com: tuple[float, float, float]
    kp_log_uniform_scale: tuple[float, float]
    damping_log_uniform_scale: tuple[float, float]
    sliding_log_uniform: tuple[float, float]
    torsion_log_uniform_scale: tuple[float, float]
    com_uniform_half_width: tuple[float, float, float]
    armature_log_uniform_scale: tuple[float, float]
    effort_uniform_scale: tuple[float, float]
    radius_range_m: tuple[float, float]
    length_range_m: tuple[float, float]
    mass_alpha_range: tuple[float, float]
    hand_alpha_range: tuple[float, float]
    hand_stretch_range: tuple[float, float]
    calibration_seed_offset: int
    joint_seed_offset: int
    dimensions_seed_offset: int
    mass_seed_offset: int
    hand_seed_offset: int

    def __call__(self, ctx: BuildContext) -> PenPhysics:
        return sample_pen_physics(self, ctx.num_envs, ctx.seed)


def sample_pen_physics(cfg: PenPhysicsCfg, n: int, seed: int) -> PenPhysics:
    """Sample each world once. Independent CPU streams preserve calibration and draw order."""
    if len(cfg.nominal_kp) != len(JOINT_NAMES) or len(cfg.nominal_damping) != len(JOINT_NAMES):
        raise ValueError("pen gains must follow canonical joint order")
    kp, kd = torch.tensor(cfg.nominal_kp), torch.tensor(cfg.nominal_damping)
    friction = torch.tensor(cfg.nominal_friction).expand(n, len(PEN_CONTACT_GEOMS), 3).clone()
    com = torch.tensor(cfg.nominal_com).reshape(1, 1, 3)
    if not all(torch.isfinite(t).all() for t in (kp, kd, friction, com)):
        raise ValueError("pen physics baselines must be finite")
    if any((t < 0).any() for t in (kp, kd, friction)):
        raise ValueError("pen physics gains/friction must be nonnegative")
    rng = torch.Generator(device="cpu").manual_seed(seed + cfg.calibration_seed_offset)

    def log_uniform(width: int, bounds: tuple[float, float]) -> torch.Tensor:
        lo, hi = bounds
        # Pinning one parameter must not move the other draws on this stream.
        unit = torch.rand(n, width, generator=rng)
        if lo == hi:
            return unit.fill_(lo)
        return (math.log(lo) + unit * math.log(hi / lo)).exp()

    kp = kp * log_uniform(len(JOINT_NAMES), cfg.kp_log_uniform_scale)
    kd = kd * log_uniform(len(JOINT_NAMES), cfg.damping_log_uniform_scale)
    friction[..., 0] = log_uniform(len(PEN_CONTACT_GEOMS), cfg.sliding_log_uniform)
    friction[..., 1] *= log_uniform(len(PEN_CONTACT_GEOMS), cfg.torsion_log_uniform_scale)
    com = com + (torch.rand(n, 1, 3, generator=rng) * 2 - 1) * torch.tensor(cfg.com_uniform_half_width)

    joints = torch.Generator(device="cpu").manual_seed(seed + cfg.joint_seed_offset)
    shape = (n, len(JOINT_NAMES))
    lo, hi = cfg.armature_log_uniform_scale
    armature = (torch.rand(shape, generator=joints) * torch.log(torch.tensor(hi / lo))).exp() * lo
    lo, hi = cfg.effort_uniform_scale
    if not 0 < lo <= hi <= 1.0:
        raise ValueError("effort scales must satisfy 0 < low <= high <= 1 (firmware limit)")
    effort = torch.rand(shape, generator=joints) * (hi - lo) + lo

    dims = torch.Generator(device="cpu").manual_seed(seed + cfg.dimensions_seed_offset)
    radius = torch.empty(n).uniform_(*cfg.radius_range_m, generator=dims)
    length = torch.empty(n).uniform_(*cfg.length_range_m, generator=dims)
    mass_rng = torch.Generator(device="cpu").manual_seed(seed + cfg.mass_seed_offset)
    mass_alpha = torch.empty(n, 1).uniform_(*cfg.mass_alpha_range, generator=mass_rng)
    hand_rng = torch.Generator(device="cpu").manual_seed(seed + cfg.hand_seed_offset)
    hand_shape = (n, len(LINK_NAMES) - 1)  # Exclude the fixed palm.
    alpha = torch.empty(hand_shape).uniform_(*cfg.hand_alpha_range, generator=hand_rng)
    stretch = torch.empty(*hand_shape, 3).uniform_(*cfg.hand_stretch_range, generator=hand_rng)
    return PenPhysics(
        kp=kp,
        damping=kd,
        friction=friction,
        com=com,
        armature_scale=armature,
        effort_scale=effort,
        radius=radius,
        length=length,
        mass_scale=(2 * mass_alpha).exp(),
        alpha=alpha,
        stretch=stretch,
    )


def write_pen_physics(ctx: ManagerContext, env_ids: torch.Tensor, writes: Mapping[str, torch.Tensor]) -> None:
    state = ctx.shared["pen_physics"]
    writes["kp"].copy_(state.kp[env_ids])
    writes["damping"].copy_(state.damping[env_ids])
    writes["friction"].copy_(state.friction[env_ids])
    writes["com"].copy_(state.com[env_ids])


@configclass(kw_only=True)
class ContactScalesCfg(SharedDataCfg):
    """One compensated contact draw per world and soft-contact group."""

    time_constant: tuple[float, float]
    damping_ratio: tuple[float, float]
    width: tuple[float, float]
    min_impedance: tuple[float, float]
    seed_offset: int

    def __call__(self, ctx: BuildContext) -> torch.Tensor:
        if self.damping_ratio[0] <= 0:
            raise ValueError("contact damping ratio must be positive")
        bounds = torch.tensor([self.time_constant, self.damping_ratio, self.width, self.min_impedance])
        low, high = bounds.unbind(1)
        rng = torch.Generator(device="cpu").manual_seed(ctx.seed + self.seed_offset)
        scales = low + torch.rand(ctx.num_envs, 4, generator=rng) * (high - low)
        # Changing damping must not also change the reference stiffness.
        scales[:, 0] /= scales[:, 1]
        return scales


def write_pen_contact_params(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    response: torch.Tensor,
    impedance: torch.Tensor,
    nominal_response: torch.Tensor,
    nominal_impedance: torch.Tensor,
    scale_key: str,
) -> None:
    """Apply each world's contact scales at startup."""
    selected = ctx.shared[scale_key][env_ids]
    response.copy_(nominal_response.unsqueeze(0) * selected[:, None, :2])
    impedance.copy_(nominal_impedance.unsqueeze(0))
    impedance[..., 0] *= selected[:, None, 3]
    impedance[..., 2] *= selected[:, None, 2]


def write_joint_parameters(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    nominal_armature: torch.Tensor,
    nominal_effort: torch.Tensor,
    writes: Mapping[str, torch.Tensor],
) -> None:
    state = ctx.shared["pen_physics"]
    writes["armature"].copy_(nominal_armature * state.armature_scale[env_ids])
    # Both torque normalization and the leaky integrator use the positive cap.
    lower, upper = nominal_effort.unbind(-1)
    if not (torch.isfinite(upper).all() and (upper > 0).all() and torch.allclose(lower, -upper)):
        raise ValueError("pen actuators require finite positive symmetric force limits")
    writes["effort"].copy_(nominal_effort * state.effort_scale[env_ids, :, None])


# Inertial randomization


@dataclass(frozen=True)
class InertialSample:
    """Mass (...), link-local COM (..., 3), and COM inertia (..., 3, 3)."""

    mass: torch.Tensor
    com: torch.Tensor
    inertia: torch.Tensor


def perturb_pseudo_inertia(
    nominal_mass: torch.Tensor,
    nominal_com: torch.Tensor,
    nominal_inertia: torch.Tensor,
    alpha: torch.Tensor,
    stretch: torch.Tensor,
) -> InertialSample:
    """Apply mjlab's density/axis-stretch subset to full COM inertia tensors.

    ``alpha`` has the mass batch shape, ``stretch`` adds a final XYZ axis.
    This evaluates J' = U J Uᵀ, exactly equivalent to mjlab's (UL)(UL)ᵀ
    for J=LLᵀ, without Cholesky/eigendecomposition or principal-frame loss.
    Inputs are borrowed and never modified. Positive-mass, physically consistent
    nominal inputs are required (exclude massless mocap links).
    """
    eye = torch.eye(3, dtype=nominal_inertia.dtype, device=nominal_inertia.device)
    c_outer = nominal_com.unsqueeze(-1) * nominal_com.unsqueeze(-2)
    origin = nominal_inertia + nominal_mass[..., None, None] * (
        nominal_com.square().sum(-1)[..., None, None] * eye - c_outer
    )
    sigma = 0.5 * origin.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * eye - origin
    # U = exp(alpha) diag(exp(d1), exp(d2), exp(d3), 1).
    density = (2 * alpha).exp()
    axes = stretch.exp()
    new_mass = nominal_mass * density
    new_com = nominal_com * axes
    new_sigma = sigma * axes.unsqueeze(-1) * axes.unsqueeze(-2) * density[..., None, None]
    new_origin = new_sigma.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * eye - new_sigma
    new_inertia = new_origin - new_mass[..., None, None] * (
        new_com.square().sum(-1)[..., None, None] * eye - new_com.unsqueeze(-1) * new_com.unsqueeze(-2)
    )
    return InertialSample(new_mass, new_com, new_inertia)


def unpack_inertia(values: torch.Tensor) -> torch.Tensor:
    """Public model six-vector [xx, yy, zz, xy, xz, yz] to full matrix."""
    xx, yy, zz, xy, xz, yz = values.unbind(-1)
    return torch.stack((xx, xy, xz, xy, yy, yz, xz, yz, zz), -1).reshape(*values.shape[:-1], 3, 3)


def write_fixed_inertial(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    nominal_mass: torch.Tensor,
    nominal_com: torch.Tensor,
    nominal_inertia: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
) -> None:
    """Hand axis stretch changes COM and inertia together."""
    state = ctx.shared["pen_physics"]
    sample = perturb_pseudo_inertia(
        nominal_mass, nominal_com, unpack_inertia(nominal_inertia), state.alpha[env_ids], state.stretch[env_ids]
    )
    sim_writes["mass"].copy_(sample.mass)
    moments, axes = principal_frame(sample.inertia)
    sim_writes["moments"].copy_(moments)
    sim_writes["axes"].copy_(axes)
    sim_writes["com"].copy_(sample.com)


# Dimension randomization


@configclass(kw_only=True)
class CapsuleScaleCfg(SharedDataCfg):
    uniform_scale: tuple[float, float]
    seed_offset: int

    def __call__(self, ctx: BuildContext) -> torch.Tensor:
        rng = torch.Generator(device="cpu").manual_seed(ctx.seed + self.seed_offset)
        return torch.empty(ctx.num_envs, 1, 1).uniform_(*self.uniform_scale, generator=rng)


def write_hand_capsule_sizes(
    ctx: ManagerContext, env_ids: torch.Tensor, *, nominal: torch.Tensor, sizes: torch.Tensor
) -> None:
    sizes.copy_(nominal * ctx.shared["robot_geom_size"][env_ids])


PEN_GEOMS = ("cube", "A_bottom", "A_top")


def pen_inertia(mass: torch.Tensor, radius: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    """Source uniform-volume shaft and two fixed 18x18x36 mm marker boxes."""
    shaft_length = length - 0.072
    end_center = length / 2 - 0.018
    shaft_volume = torch.pi * radius.square() * shaft_length
    box_volume = 0.018 * 0.018 * 0.036
    density = mass / (shaft_volume + 2 * box_volume)
    shaft_mass, box_mass = density * shaft_volume, density * box_volume
    axial = shaft_mass * radius.square() / 2 + 2 * box_mass * (0.018**2 + 0.018**2) / 12
    transverse = shaft_mass * (3 * radius.square() + shaft_length.square()) / 12
    transverse += 2 * box_mass * ((0.018**2 + 0.036**2) / 12 + end_center.square())
    zero = torch.zeros_like(axial)
    return torch.stack((axial, transverse, transverse, zero, zero, zero), -1)


def write_pen_dimensions(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    nominal_sizes: torch.Tensor,
    nominal_poses: torch.Tensor,
    nominal_mass: torch.Tensor,
    writes: Mapping[str, torch.Tensor],
) -> None:
    state = ctx.shared["pen_physics"]
    r, total = state.radius[env_ids], state.length[env_ids]
    mass = nominal_mass * state.mass_scale[env_ids]
    writes["sizes"].copy_(nominal_sizes)
    writes["poses"].copy_(nominal_poses)
    writes["sizes"][:, 0, 0] = r
    writes["sizes"][:, 0, 1] = (total - 0.072) / 2
    center = total / 2 - 0.018
    writes["poses"][:, 1, 0] = -center
    writes["poses"][:, 2, 0] = center
    writes["mass"].copy_(mass)
    writes["moments"].copy_(pen_inertia(mass[:, 0], r, total)[:, None, :3])
    writes["axes"].zero_()
    writes["axes"][..., 3] = 1.0
