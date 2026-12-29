"""Effort reward units, per-world denominator and overload lifecycle."""

import pytest
import torch
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.random import RandomSource

from wuji_mxlab.tasks.pen_spin.mdp.rewards import (
    SustainedOvercurrent,
    SustainedOvercurrentCfg,
    normalized_joint_torques_l2,
)


def setup() -> tuple[ManagerContext, SustainedOvercurrent, torch.Tensor, torch.Tensor]:
    force = torch.tensor([[1.0, -2.0], [1.0, -2.0]])
    limits = torch.tensor([[2.0, 4.0], [1.0, 2.0]])
    ctx = ManagerContext(
        env_id=torch.arange(2),
        actions={},
        commands={},
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros(2, 1, dtype=torch.bool),
        terminated=torch.zeros(2, dtype=torch.bool),
        truncated=torch.zeros(2, dtype=torch.bool),
        sim_failed=torch.zeros(2, dtype=torch.bool),
        episode_steps=torch.zeros(2, dtype=torch.long),
        common_steps=torch.zeros((), dtype=torch.long),
        max_episode_steps=3000,
        rand=RandomSource(),
        reward=torch.zeros(2),
    )
    reward = SustainedOvercurrent(charge=torch.zeros(2, 2), charge_s=1.0, leak_s=2.0, threshold=0.8)
    return ctx, reward, force, torch.stack((-limits, limits), dim=-1)


def test_nominal_torque_and_world_specific_load_are_distinct() -> None:
    ctx, reward, force, ranges = setup()
    charge = reward.charge
    torch.testing.assert_close(
        normalized_joint_torques_l2(ctx, actuator_force=force, nominal_force_range=ranges[0]), torch.full((2,), 0.5)
    )
    torch.compile(reward.update, backend="eager", fullgraph=True)(ctx, actuator_force=force, force_range=ranges)
    torch.testing.assert_close(charge, torch.tensor([[0.01, 0.01], [0.02, 0.02]]))
    before = charge.clone()
    assert not reward.compute(ctx).any()
    reward.compute(ctx)
    torch.testing.assert_close(charge, before)


def test_short_peak_is_free_sustained_load_penalized_and_release_leaks() -> None:
    ctx, reward, force, ranges = setup()
    charge = reward.charge

    def update() -> None:
        reward.update(ctx, actuator_force=force, force_range=ranges)

    force.fill_(100.0)
    update()
    assert not reward.compute(ctx).any()
    for _ in range(100):
        update()
    torch.testing.assert_close(charge, torch.ones(2, 2))
    torch.testing.assert_close(reward.compute(ctx), torch.full((2,), 2.0))
    force.zero_()
    update()
    torch.testing.assert_close(charge, torch.full((2, 2), 0.99))
    reward.reset(ctx, torch.tensor([1]))
    torch.testing.assert_close(charge[0], torch.full((2,), 0.99))
    assert not charge[1].any()


def test_disabled_actuator_leaks_without_accumulating_load() -> None:
    ctx, reward, force, ranges = setup()
    ranges[0, 0] = 0.0
    reward.charge.fill_(1.0)
    reward.update(ctx, actuator_force=force, force_range=ranges)
    assert reward.charge[0, 0].item() == pytest.approx(0.99)
    assert torch.isfinite(reward.compute(ctx)).all()


@pytest.mark.parametrize("params", [{"threshold": 1.0}, {"charge_s": 0.0}, {"leak_s": float("inf")}])
def test_invalid_overcurrent_settings_fail_at_build(params: dict[str, float]) -> None:
    cfg = SustainedOvercurrentCfg(weight=-1.0, **params)
    with pytest.raises(ValueError):
        cfg(BuildContext(cfg=None, actions={}, commands={}, num_envs=2, seed=1))


@pytest.mark.integration
def test_actual_pen_force_query_and_partial_episode_reset() -> None:
    from motrix_env_core.manager.env import ManagerEnv

    from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import make_pen_cfg

    cfg = make_pen_cfg().for_play()
    env = ManagerEnv(cfg, num_envs=2, seed=101, headless=True)
    env.reset()
    term = env._reward_manager.terms["overcurrent"]
    charge = term.dispatch.charge
    assert not charge.any()
    params = term.kwargs
    reads = env.sim.compile_reads({"force": params["actuator_force"], "range": params["force_range"]})
    reads.execute()
    nominal = reads.view("range").clone()
    # Change the actual cap after startup, independently of the task's DR samples.
    override = env.sim.compile_writes({"range": params["force_range"].selection.write.force_range})
    bounds = nominal.clone()
    bounds[0] *= 0.5
    bounds[0, 0] = 0.0  # Backend accepts a disabled actuator after startup.
    override.buffer("range").copy_(bounds)
    override.execute()
    state = env.step(torch.ones(2, 20))
    reads.execute()
    force = reads.view("force")
    torch.testing.assert_close(reads.view("range"), bounds)
    assert force[0].abs().max() > 0
    assert (force.abs() <= bounds[..., 1] + 1e-5).all()
    assert torch.isfinite(state.reward).all()
    load = torch.zeros_like(force)
    enabled = bounds[..., 1] > 0
    load[enabled] = force[enabled].abs() / bounds[..., 1][enabled]
    torch.testing.assert_close(charge, cfg.ctrl_dt * load.clamp(max=1.0) / cfg.rewards["overcurrent"].charge_s)
    torque = (force / nominal[..., 1]).square().sum(-1)
    torch.testing.assert_close(state.reward_terms["torque"], torque * cfg.rewards["torque"].weight * cfg.ctrl_dt)
    torch.testing.assert_close(state.metrics["step/pen/actuator_saturation_share"], (load >= 0.98).float().mean(-1))
    charge.fill_(0.9)
    env.reset(torch.tensor([1]), sim_reset_ids=torch.tensor([0]))
    torch.testing.assert_close(charge[0], torch.full((20,), 0.9))
    assert not charge[1].any()
