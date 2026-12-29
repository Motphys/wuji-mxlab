"""Numerical and lifecycle contracts for the pre-physics pen-spin disturbances."""

import math

import pytest
import torch
from motrix_env_core.base import EnvCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.sim.selection.link import LinkSelector

from wuji_mxlab.tasks.pen_spin.mdp.curriculums import DisturbanceSchedule
from wuji_mxlab.tasks.pen_spin.mdp.events import (
    FingertipDisturbance,
    FingertipDisturbanceCfg,
    PenDisturbance,
    PenDisturbanceCfg,
)


@pytest.fixture
def batch() -> tuple[
    ManagerContext, PenDisturbance, FingertipDisturbance, dict[str, torch.Tensor], dict[str, torch.Tensor]
]:
    n = 4
    build = BuildContext(EnvCfg(sim=SimCfg(gravity=(0, 0, -10))), {}, {}, num_envs=n, seed=1)
    pen = PenDisturbanceCfg(pen=LinkSelector(entity=None, names="cube"))(build).dispatch
    tips = FingertipDisturbanceCfg(
        tips=LinkSelector(entity=None, names=tuple(f"right_finger{i}_link4" for i in range(1, 6))),
        tip_radii=(0.01, 0.02, 0.03, 0.04, 0.05),
    )(build).dispatch
    assert isinstance(pen, PenDisturbance) and isinstance(tips, FingertipDisturbance)
    ctx = ManagerContext(
        env_id=torch.arange(n),
        actions={},
        commands={},
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros(n, 1, dtype=torch.bool),
        terminated=torch.zeros(n, dtype=torch.bool),
        truncated=torch.zeros(n, dtype=torch.bool),
        sim_failed=torch.zeros(n, dtype=torch.bool),
        episode_steps=torch.full((n,), 50),
        common_steps=torch.tensor(150),
        max_episode_steps=3000,
        rand=RandomSource(),
        reward=torch.zeros(n),
        shared={"disturbance_schedule": DisturbanceSchedule(100.0, 200.0, 0)},
    )
    pen_inputs = {
        "mass": torch.arange(1, n + 1, dtype=torch.float32),
        "inertia": torch.tensor([[2.0, 3.0, 4.0, 0.25, 0.0, 0.0]]).repeat(n, 1),
        "quat": torch.tensor([[0, 0, math.sqrt(0.5), math.sqrt(0.5)]]).repeat(n, 1),
        "output": torch.full((n, 6), torch.nan),
    }
    tip_inputs = {
        "mass": torch.arange(1.0, 5 * n + 1).reshape(n, 5),
        "output": torch.full((n, 5, 6), torch.nan),
    }
    return ctx, pen, tips, pen_inputs, tip_inputs


def test_pen_warmup_inertia_decay_and_silence(batch) -> None:
    ctx, state, _, inputs, _ = batch
    ctx.episode_steps[0] = 49
    torch.compile(state.update, backend="eager", fullgraph=True)(ctx, ctx.env_id, **inputs)
    pulse = state.wrench.clone()
    assert not pulse[0].any() and state.time_left[0] == 0
    acceleration = pulse[1:, :3].norm(dim=-1) / inputs["mass"][1:]
    assert ((5 <= acceleration) & (acceleration <= 10)).all()
    # Rotation by +90 degrees about Z exchanges X/Y and negates the cross term.
    world_inertia = torch.tensor([[3, -0.25, 0], [-0.25, 2, 0], [0, 0, 4]])
    alpha = torch.linalg.solve(world_inertia, pulse[1:, 3:].T).T
    torch.testing.assert_close(alpha.norm(dim=-1), acceleration * (375 / 20))
    duration = state.time_left[1:].clone()
    assert ((duration >= 0.2) & (duration <= 0.4)).all()
    ctx.episode_steps.add_(1)
    ctx.common_steps.zero_()
    state.update(ctx, ctx.env_id, **inputs)
    assert state.active[0] and not inputs["output"][0].any()
    torch.testing.assert_close(state.wrench[1:], pulse[1:] * 0.02 ** (ctx.dt / duration[:, None]))
    # At zero strength the ongoing pulse still decays but the axial output vanishes.
    torch.testing.assert_close(inputs["output"][1:, 4], torch.zeros(3), atol=1e-4, rtol=0)
    state.time_left[1] = ctx.dt
    state.update(ctx, ctx.env_id, **inputs)
    assert not inputs["output"][1].any() and 0.5 <= state.time_left[1] <= 1.2
    assert not state.active[1] and state.active[2]


def test_independent_tip_clocks_hold_world_wrench_and_clear_on_expiry(batch) -> None:
    ctx, _, state, _, inputs = batch
    ctx.episode_steps.zero_()
    state.time_left[:, 2] = 0.4
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        state.update(ctx, ctx.env_id, **inputs)
    pulse = inputs["output"].clone()
    assert not pulse[:, 2].any() and state.active.sum() == 16
    force, torque = pulse.split(3, -1)
    assert torque.norm() > 0
    torch.testing.assert_close(torch.linalg.vecdot(force, torque), torch.zeros(4, 5), atol=0.005, rtol=0)
    assert (torque.norm(dim=-1) <= force.norm(dim=-1) * state.radius).all()
    assert (force.norm(dim=-1) <= 20 * inputs["mass"] * state.force_scale).all()
    state.time_left[1, 0] = ctx.dt
    ctx.common_steps.zero_()
    state.update(ctx, ctx.env_id, **inputs)
    pulse[1, 0] = 0
    torch.testing.assert_close(inputs["output"], pulse)
    assert not state.active[1, 0] and 0.5 <= state.time_left[1, 0] + ctx.dt <= 1.5


def test_reset_only_selected_lanes_and_stagger_tip_clocks(batch) -> None:
    ctx, pen, tips, pen_inputs, tip_inputs = batch
    pen.update(ctx, ctx.env_id, **pen_inputs)
    tips.update(ctx, ctx.env_id, **tip_inputs)
    selected = torch.tensor([3, 1])
    untouched = torch.tensor([0, 2])
    prior = tips.time_left.clone()
    for state in (pen, tips):
        pulse = state.wrench.clone()
        state.reset(ctx, selected)
        assert not state.wrench[selected].any() and not state.active[selected].any()
        torch.testing.assert_close(state.wrench[untouched], pulse[untouched])
    assert not pen.time_left[selected].any() and (pen.decay[selected] == 1).all()
    torch.testing.assert_close(tips.time_left[untouched], prior[untouched])
    phases = tips.time_left[selected]
    assert ((phases >= 0) & (phases < 1.5)).all() and (phases.std(dim=1) > 0).all()


@pytest.mark.parametrize("strength", [0.0, 0.5, 1.0])
def test_rotating_shaft_clips_only_current_axial_output(batch, strength: float) -> None:
    ctx, state, _, inputs, _ = batch
    ctx.common_steps.fill_(100 + int(strength * 100))
    state.active.fill_(True)
    state.time_left.fill_(0.25)
    state.decay.fill_(0.5)
    inputs["inertia"][:, 0] = torch.tensor([1e-6, 2e-6, 1e-6, 2e-6])
    inputs["inertia"][:, 3:] = 0.0
    pulse = torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.02, 0.03]]).repeat(4, 1)
    pulse[1, 4] *= -1
    pulse[2, 4] = 0.0001
    state.wrench.copy_(pulse)
    # A quarter turn about Z places the shaft along world Y.
    state.update(ctx, ctx.env_id, **inputs)
    expected = pulse * 0.5
    limit = inputs["inertia"][:, 0] * 375 * strength
    expected[:, 4] = expected[:, 4].clamp(-limit, limit)
    torch.testing.assert_close(inputs["output"], expected, atol=1e-8, rtol=1e-5)
    torch.testing.assert_close(state.wrench, pulse * 0.5)
    # Return to X: the previously suppressed transverse component must recover.
    inputs["quat"][:] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    state.update(ctx, ctx.env_id, **inputs)
    torch.testing.assert_close(inputs["output"], pulse * 0.25)
