# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from motrix_env_core.manager.actions import ActionManager
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.kernel_data import validate_kernel_data
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap

from wuji_mxlab.tasks.reorient.math import quat_error_magnitude, random_quat_from_uniform
from wuji_mxlab.tasks.reorient.mdp.actions import (
    JointPositionOffsetEMAAction,
    JointPositionOffsetEMAActionCfg,
    warmup_steps,
)
from wuji_mxlab.tasks.reorient.mdp.commands import InHandReorientCommand, InHandReorientCommandCfg


def build_context(n: int = 2) -> BuildContext:
    return BuildContext(
        cfg=SimpleNamespace(ctrl_dt=0.02, max_episode_steps=2500), actions={}, commands={}, num_envs=n, seed=1
    )


def runtime_context(
    command: InHandReorientCommand | None = None, n: int = 2, *, manager: ActionManager | None = None
) -> ManagerContext:
    if command is not None:
        identity = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(n, -1).clone()
        command.sim.update({"object_quat": identity.clone(), "tag_quat": identity[:, None]})
    return ManagerContext(
        env_id=torch.arange(n),
        actions=manager.terms if manager is not None else {},
        commands={"reorient_command": command} if command is not None else {},
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros(n, 1, dtype=torch.bool),
        terminated=torch.zeros(n, dtype=torch.bool),
        truncated=torch.zeros(n, dtype=torch.bool),
        sim_failed=torch.zeros(n, dtype=torch.bool),
        episode_steps=torch.zeros(n, dtype=torch.long),
        common_steps=torch.zeros((), dtype=torch.long),
        max_episode_steps=2500,
        rand=RandomSource(),
        reward=torch.zeros(n),
    )


def bind_action(cfg: JointPositionOffsetEMAActionCfg, ctx: BuildContext) -> ActionManager:
    manager = ActionManager(
        {"joint_pos": cfg},
        ctx,
        SceneEntityMap(entities={"robot": EntityNames(actuators={"joint": "motor"})}, actuator_names=("motor",)),
        {"joint_pos": {"ctrl_range": torch.tensor([[-1.0, 1.0]])}},
    )
    manager.terms["joint_pos"].sim["ctrl"] = torch.empty(ctx.num_envs, 1)
    return manager


def test_action_warmup_clamp_soft_limit_ema_and_raw_history() -> None:
    cfg = JointPositionOffsetEMAActionCfg(
        default_joint_pos=(0.1,),
        lower_limits=(-0.2,),
        upper_limits=(0.3,),
        encoder_bias_range=(0.0, 0.0),
        ema_alpha=0.3,
    )
    manager = bind_action(cfg, build_context())
    ctx = runtime_context(manager=manager)
    term = manager.terms["joint_pos"]
    assert isinstance(term, JointPositionOffsetEMAAction)
    assert warmup_steps(0.4, 0.02) == 20
    raw = torch.tensor([[3.0], [-2.0]])
    process = torch.compile(manager.process_actions, backend="eager", fullgraph=True)
    for _ in range(20):
        process(ctx, raw)
        torch.testing.assert_close(term.sim["ctrl"], torch.full((2, 1), 0.1))
        ctx.episode_steps.add_(1)
    torch.testing.assert_close(term.current(), torch.tensor([[3.0], [-2.0]]))
    process(ctx, raw)
    result = term.sim["ctrl"]
    torch.testing.assert_close(result, torch.tensor([[0.16], [0.01]]))
    # Limit applies before EMA; policy clamp precedes offset (not target clamp).
    ctx.episode_steps.add_(1)
    process(ctx, torch.zeros_like(raw))
    torch.testing.assert_close(term.previous(), torch.tensor([[3.0], [-2.0]]))
    other_target = term.processed_action[1].clone()
    ptr = term.raw_history.action_ptr.clone()
    ctx.episode_steps.add_(1)
    manager.reset(torch.tensor([0]))
    ctx.episode_steps[0] = 0
    torch.testing.assert_close(term.processed_action[0], torch.tensor([0.1]))
    torch.testing.assert_close(term.processed_action[1], other_target)
    assert term.raw_history.action_queue[0].count_nonzero() == 0
    torch.testing.assert_close(term.raw_history.action_ptr, ptr)
    process(ctx, raw)
    assert ctx.episode_steps.tolist() == [0, 22]
    torch.testing.assert_close(term.sim["ctrl"], torch.tensor([[0.1], [-0.0341]]))
    # Resume at the warmup boundary without replaying the intervening actions.
    ctx.episode_steps[0] = 20
    process(ctx, raw)
    torch.testing.assert_close(term.sim["ctrl"][0], torch.tensor([0.16]))


def test_encoder_bias_changes_only_executed_target_and_survives_reset() -> None:
    bias = torch.tensor([[0.01], [-0.01]])
    cfg = JointPositionOffsetEMAActionCfg(
        default_joint_pos=(0.1,), lower_limits=(-0.2,), upper_limits=(0.3,), encoder_bias_range=(-0.01, 0.01)
    )
    manager = bind_action(cfg, build_context())
    ctx = runtime_context(manager=manager)
    term = manager.terms["joint_pos"]
    assert isinstance(term, JointPositionOffsetEMAAction)
    term.encoder_bias.copy_(bias)
    manager.process_actions(ctx, torch.zeros(2, 1))
    executed = term.sim["ctrl"].clone()
    torch.testing.assert_close(executed, torch.tensor([[0.09], [0.11]]))
    torch.testing.assert_close(term.processed_action, torch.full((2, 1), 0.1))
    manager.reset(torch.tensor([0]))
    torch.testing.assert_close(term.encoder_bias, bias)
    manager.process_actions(ctx, torch.zeros(2, 1))
    torch.testing.assert_close(term.sim["ctrl"], executed)


def test_action_bias_seed_bounds_play_zero_and_independent_storage() -> None:
    cfg = JointPositionOffsetEMAActionCfg(
        default_joint_pos=(0.1,), lower_limits=(-0.2,), upper_limits=(0.3,), encoder_bias_range=(-0.01, 0.01)
    )
    one = bind_action(cfg, build_context(128))
    two = bind_action(cfg, build_context(128))
    bias = one.terms["joint_pos"].encoder_bias
    expected = torch.empty(128, 1).uniform_(-0.01, 0.01, generator=torch.Generator().manual_seed(1 + 0xB1A5))
    assert torch.equal(bias, expected) and torch.equal(bias, two.terms["joint_pos"].encoder_bias)
    assert bias.data_ptr() != two.terms["joint_pos"].encoder_bias.data_ptr()
    assert bias.min() >= -0.01 and bias.max() <= 0.01 and bias.unique().numel() > 1
    before = bias.clone()
    one.reset(torch.tensor([7, 1]))
    assert torch.equal(before, bias)
    cfg.encoder_bias_range = (0.0, 0.0)
    assert not bind_action(cfg, build_context()).terms["joint_pos"].encoder_bias.any()
    cfg.encoder_bias_range = (0.1, -0.1)
    with pytest.raises(ValueError, match="finite and ordered"):
        bind_action(cfg, build_context())


def test_quaternion_convention_sampling_and_sign() -> None:
    xyzw = torch.tensor([[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
    assert quat_error_magnitude(xyzw[:1], xyzw[1:]).item() == pytest.approx(torch.pi)
    torch.testing.assert_close(quat_error_magnitude(xyzw, -xyzw), torch.zeros(2))
    torch.manual_seed(10)
    samples = random_quat_from_uniform(torch.rand(12000, 3))
    torch.testing.assert_close(samples.norm(dim=-1), torch.ones(12000), atol=2e-7, rtol=1e-6)
    assert samples.mean(0).abs().max() < 0.025
    torch.testing.assert_close(samples.square().mean(0), torch.full((4,), 0.25), atol=0.012, rtol=0)


def test_fsm_contiguous_hold_snapshot_delay_and_advance_order() -> None:
    command = InHandReorientCommandCfg(success_hold_steps=2, goal_switch_delay=3)(build_context())
    validate_kernel_data(command, context="test command")
    ctx = runtime_context(command)
    command.update(ctx)
    assert command.hold_counter.tolist() == [1, 1]
    # A broken approach clears contiguous hold on lane one only.
    command.sim["object_quat"][1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    command.update(ctx)
    assert command.success_achieved.tolist() == [True, False]
    assert command.window_timer.tolist() == [1, 0]
    assert command.reward_hold_counter_snapshot.tolist() == [0, 0]
    # Loss of alignment does not exit the window or decrement its reward count.
    command.sim["object_quat"][0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    command.update(ctx)
    assert command.window_timer.tolist() == [2, 0]
    command.sim["object_quat"][0] = command.command[0]
    old_goal = command.command.clone()
    command.update(ctx)
    assert command.goal_switched.tolist() == [True, False]
    assert command.reward_window_timer.tolist() == [3, 0]
    assert command.reward_hold_counter_snapshot.tolist() == [1, 0]
    assert command.window_timer.tolist() == [0, 0]
    assert command.goal_reach_count.tolist() == [1, 0]
    assert command.success_interval_sum.tolist() == [2, 0]  # Excludes the two post-success steps.
    torch.testing.assert_close(command.command, old_goal)  # rewards read old goal
    command.advance(ctx)
    assert not torch.equal(command.command[0], old_goal[0])
    torch.testing.assert_close(command.command[1], old_goal[1])
    command.reset(ctx, torch.tensor([0]), torch.tensor([True]))
    assert command.goal_reach_count.tolist() == [0, 0]
    assert command.success_interval_sum.tolist() == [0, 0]
    assert not command.goal_switched.any()
    torch.testing.assert_close(command.command.norm(dim=-1), torch.ones(2))


def test_min_goal_interval_and_50hz_boundaries() -> None:
    command = InHandReorientCommandCfg(success_hold_steps=1, goal_switch_delay=1, min_goal_interval=0.1)(
        build_context()
    )
    ctx = runtime_context(command)
    for _ in range(4):
        command.update(ctx)
        assert not command.goal_switched.any()
    command.update(ctx)
    assert command.goal_switched.all()
    assert command.reward_window_timer.tolist() == [5, 5]
    default = InHandReorientCommandCfg()(build_context())
    ctx = runtime_context(default)
    for _ in range(12):
        default.update(ctx)
        assert not default.success_achieved.any()
    default.update(ctx)
    assert default.success_achieved.all()
    assert default.window_timer.tolist() == [1, 1]
    for _ in range(48):
        default.update(ctx)
        assert not default.goal_switched.any()
    default.update(ctx)
    assert default.goal_switched.all()
    assert default.reward_hold_counter_snapshot.tolist() == [49, 49]


def test_command_hooks_trace_fullgraph() -> None:
    command = InHandReorientCommandCfg(success_hold_steps=1, goal_switch_delay=1)(build_context())
    ctx = runtime_context(command)

    def evaluate() -> None:
        command.update(ctx)
        command.advance(ctx)

    torch.compile(evaluate, backend="eager", fullgraph=True)()
    assert command.goal_switched.all()

    def reset(ids: torch.Tensor, episode: torch.Tensor) -> None:
        command.reset(ctx, ids, episode)

    torch.compile(reset, backend="eager", fullgraph=True)(torch.tensor([1]), torch.tensor([True]))
    assert command.goal_reach_count.tolist() == [1, 0]


def test_fixed_reset_tag_and_partial_reset() -> None:
    command = InHandReorientCommandCfg(reset_tag_quat_xyzw=(1.0, 0.0, 0.0, 0.0))(build_context())
    ctx = runtime_context(command)
    command.sim["tag_quat"].zero_()  # explicit fixed reset pose does not need snapshot
    command.hold_counter[:] = 7
    command.reset(ctx, torch.tensor([1]), torch.tensor([False]))
    assert command.hold_counter.tolist() == [7, 0]
    torch.testing.assert_close(command.command.norm(dim=-1), torch.ones(2))
