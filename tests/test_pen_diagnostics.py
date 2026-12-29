"""Per-environment diagnostics retain action history and episode ownership."""

import pytest
import torch
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.metrics import MetricsManager
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.mdp.rewards import action_rate_reward
from test_pen_terms import history_action

from wuji_mxlab.tasks.pen_spin.mdp.metrics import (
    action_acc_sq,
    actuator_saturation_share,
    joint_vel_rms,
)
from wuji_mxlab.tasks.pen_spin.pen_spin_terms import pen_diagnostics_cfg


def diagnostic_context() -> ManagerContext:
    action = history_action(BuildContext(cfg=None, actions={}, commands={}, num_envs=2, seed=7), 2)
    action.raw_history.action_queue[:, 1] = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    action.raw_history.action_queue[:, 2].fill_(3)
    action.raw_history.action_ptr.fill_(2)
    return ManagerContext(
        env_id=torch.arange(2),
        actions={"joint_pos": action},
        commands={},
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros(2, dtype=torch.bool),
        terminated=torch.zeros(2, dtype=torch.bool),
        truncated=torch.zeros(2, dtype=torch.bool),
        sim_failed=torch.zeros(2, dtype=torch.bool),
        episode_steps=torch.zeros(2, dtype=torch.long),
        common_steps=torch.zeros((), dtype=torch.long),
        max_episode_steps=3000,
        rand=RandomSource(),
        reward=torch.zeros(2),
    )


def test_diagnostics_are_independent_lane_values_without_history_writes() -> None:
    ctx = diagnostic_context()
    history = ctx.actions["joint_pos"].raw_history
    queue = history.action_queue.clone()
    metrics = pen_diagnostics_cfg()
    for name, expected in (("pen/action_rate_sq", [8.0, 2.0]), ("pen/action_acc_sq", [2.0, 2.0])):
        cfg = metrics[name]
        compiled = torch.compile(cfg.func, backend="eager", fullgraph=True)
        for _ in range(2):
            torch.testing.assert_close(compiled(ctx, **cfg.params), torch.tensor(expected))
    torch.testing.assert_close(history.action_queue, queue)
    torch.testing.assert_close(
        joint_vel_rms(ctx, joint_vel=torch.tensor([[3.0, 4.0], [0.0, 0.0]])),
        torch.tensor([12.5**0.5, 0.0]),
    )
    limits = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
    torch.testing.assert_close(
        actuator_saturation_share(
            ctx,
            actuator_force=torch.tensor([[0.98, -1.96], [0.98, 0.5]]),
            force_range=torch.stack((-limits, limits), -1),
        ),
        torch.tensor([1.0, 0.0]),
    )
    # The action ring pointer wraps; diagnostics do not maintain a second history.
    history.action_ptr.zero_()
    torch.testing.assert_close(action_rate_reward(ctx, "joint_pos"), torch.tensor([18.0, 18.0]))
    torch.testing.assert_close(action_acc_sq(ctx), torch.tensor([50.0, 32.0]))


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_values_follow_raw_formulas_without_masking_other_metrics(invalid: float) -> None:
    ctx = diagnostic_context()
    velocity = torch.tensor([[invalid, 0.0], [3.0, 4.0]])
    actual = joint_vel_rms(ctx, joint_vel=velocity)
    assert not torch.isfinite(actual[0])
    assert actual[1] == pytest.approx(12.5**0.5)
    torch.testing.assert_close(action_rate_reward(ctx, "joint_pos"), torch.tensor([8.0, 2.0]))
    # As in mjlab, saturation is a raw comparison, not a finite-value filter.
    force = torch.full((2, 2), invalid)
    expected = 0.0 if invalid != invalid else 1.0
    torch.testing.assert_close(
        actuator_saturation_share(ctx, actuator_force=force, force_range=torch.tensor([-1.0, 1.0]).expand(2, 2, 2)),
        torch.full((2,), expected),
    )
    velocity.fill_(invalid)
    assert not torch.isfinite(joint_vel_rms(ctx, joint_vel=velocity)).any()
    ctx.actions["joint_pos"].raw_history.action_queue[:, 0].fill_(invalid)
    assert not torch.isfinite(action_acc_sq(ctx)).any()


def test_partial_reset_stages_each_lanes_own_episode_mean() -> None:
    ctx = diagnostic_context()
    manager = MetricsManager(2)
    build = BuildContext(cfg=None, actions=ctx.actions, commands=ctx.commands, num_envs=2, seed=7)
    name = "pen/action_rate_sq"
    cfg = pen_diagnostics_cfg()[name]
    manager.build_terms({name: cfg}, build)
    manager.accumulate(name, cfg.func(ctx, **cfg.params))  # [8, 2]
    manager.reset(torch.tensor([1]))
    ended = manager.episode_metrics[name]
    torch.testing.assert_close(ended.total, torch.tensor([0.0, 2.0], dtype=torch.float64))
    torch.testing.assert_close(ended.count, torch.tensor([0, 1]))
    torch.testing.assert_close(manager.metrics[f"step/{name}"], torch.tensor([8.0, 2.0]))
    manager.begin_step()
    ctx.actions["joint_pos"].raw_history.action_queue[:, 2] = torch.tensor([[2.0, 2.0], [4.0, 4.0]])
    manager.accumulate(name, cfg.func(ctx, **cfg.params))  # [2, 8]
    manager.reset(torch.tensor([0, 1]))
    torch.testing.assert_close(ended.total, torch.tensor([5.0, 8.0], dtype=torch.float64))
    torch.testing.assert_close(ended.count, torch.tensor([1, 1]))
    manager.begin_step()
    manager.reset(torch.tensor([1]))  # zero-step reset emits no episode
    assert not ended.count.any()
