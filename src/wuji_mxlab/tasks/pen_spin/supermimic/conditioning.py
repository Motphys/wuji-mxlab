"""Privileged dynamics inputs. Never append these to policy or value observations."""

from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_rl_supermimic.world_context import WorldContextTerm, WorldContextTermCfg

from ..sensors import PEN_CONTACT_GEOMS
from .states import DOF

# Frame at capture, six world-frame wrenches, remaining seconds and pen decay.
PULSES = 1 + 36 + 6 + 1
# Gains, armature and limits, two friction coefficients per geom, pen COM
# and dimensions/mass, four inertia draws per link, two solver groups and size.
STATIC = 4 * DOF + 2 * len(PEN_CONTACT_GEOMS) + 6 + 4 * DOF + 9


def physics_features(shared):
    p = shared["pen_physics"]
    return torch.cat(
        (
            p.kp,
            p.damping,
            p.armature_scale,
            p.effort_scale,
            p.friction[..., :2].flatten(1),
            p.com.flatten(1),
            p.radius[:, None],
            p.length[:, None],
            p.mass_scale,
            p.alpha,
            p.stretch.flatten(1),
            shared["contact_params_cover"],
            shared["contact_params_pad"],
            shared["robot_geom_size"].flatten(1),
        ),
        -1,
    )


@configclass(kw_only=True)
class PhysicsCfg(WorldContextTermCfg):
    def __call__(self, ctx):
        # Startup draws are immutable. The learner builds only the layout.
        values = physics_features(ctx.shared) if "pen_physics" in ctx.shared else None

        def capture(manager, out):
            out.copy_(values)

        return WorldContextTerm(STATIC, capture, (0.0,) * STATIC, (1.0,) * STATIC)


@configclass(kw_only=True)
class PulseCfg(WorldContextTermCfg):
    def __call__(self, ctx):
        def capture(manager, out):
            # The command clock is the pre-action frame. The events run later.
            out[:, 0].copy_(manager.commands["motion"].frame)
            out[:, 1:].zero_()

        return WorldContextTerm(PULSES, capture, (0.0,) * PULSES, (1.0,) * PULSES, dynamics=False)


def record_pulses(events, out):
    """Read the native write buffers after step events and before physics.

    The pen term's own wrench is pre-limit. Its write buffer contains the
    actual torque after projection and clipping along the current shaft.
    """
    pen = events.terms["pen_disturbance"].dispatch
    tips = events.terms["fingertip_disturbance"].dispatch
    writes = events._step_buffers
    out[:, 1:].copy_(
        torch.cat(
            (
                writes["pen_disturbance"]["params['output']"].reshape(len(out), 6),
                writes["fingertip_disturbance"]["params['output']"].reshape(len(out), 30),
                pen.time_left[:, None],
                tips.time_left,
                pen.decay[:, None],
            ),
            -1,
        )
    )


@dataclass(frozen=True)
class ActiveWrenches:
    dt: float

    def __call__(self, state, context):
        # WM supervision supplies a fresh context every step. Actor rollouts
        # reuse the initial one, so expire held pulses and decay the pen force.
        age = (state["control"][..., -1:] - context[..., :1]).clamp_min(0)
        pulses = context[..., 1:PULSES]
        pen, tips, remaining, decay = pulses.split((6, 30, 6, 1), -1)
        active = remaining > age * self.dt
        forces = torch.cat((pen * decay.pow(age), tips), -1)
        return (forces.unflatten(-1, (6, 6)) * active.unsqueeze(-1)).flatten(-2)
