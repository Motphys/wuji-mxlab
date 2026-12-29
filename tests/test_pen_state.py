# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace

import torch
from motrix_env_core.manager.actions import ActionManager
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.kernel_data import validate_kernel_data
from motrix_env_core.manager.metrics import collect_metrics
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.selection.actuator import ActuatorSelector

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES
from wuji_mxlab.tasks.pen_spin.mdp.actions import SingleHandResidualEMAAction, SingleHandResidualEMAActionCfg
from wuji_mxlab.tasks.pen_spin.mdp.commands import SingleHandTrackingCommandCfg
from wuji_mxlab.tasks.pen_spin.mdp.curriculums import DisturbanceScheduleCfg
from wuji_mxlab.tasks.pen_spin.mdp.randomization import EncoderBiasCfg
from wuji_mxlab.tasks.pen_spin.tooling.clip_store import DATA_ROOT


def build(n=3, commands=None):
    return BuildContext(
        cfg=SimpleNamespace(ctrl_dt=0.02, max_episode_steps=3000, max_common_steps=400_000),
        actions={},
        commands=commands or {},
        num_envs=n,
        seed=17,
    )


def runtime(command, n=3):
    identity = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(n, -1)
    command.sim.update(
        palm_pos=torch.zeros(n, 3),
        palm_quat=identity.clone(),
        object_pos=torch.zeros(n, 3),
        object_quat=identity.clone(),
    )
    return ManagerContext(
        env_id=torch.arange(n),
        actions={},
        commands={"motion": command},
        shared={"disturbance_schedule": DisturbanceScheduleCfg()(build(n))},
        metrics=dict(collect_metrics(command, n, context="motion", context_path=("motion",))),
        dt=0.02,
        sim_reset_requested=torch.zeros(n, dtype=torch.bool),
        terminated=torch.zeros(n, dtype=torch.bool),
        truncated=torch.zeros(n, dtype=torch.bool),
        sim_failed=torch.zeros(n, dtype=torch.bool),
        episode_steps=torch.zeros(n, dtype=torch.long),
        common_steps=torch.zeros((), dtype=torch.long),
        max_episode_steps=3000,
        rand=RandomSource(),
        reward=torch.zeros(n),
    )


def motion(**kwargs):
    return SingleHandTrackingCommandCfg(recipe_path=str(DATA_ROOT / "recipe/01_single_axis.json"), **kwargs)(build())


def bind_action(
    cfg: SingleHandResidualEMAActionCfg, ctx: BuildContext, *, bias_range: tuple[float, float] = (0.0, 0.0)
) -> tuple[ActionManager, SingleHandResidualEMAAction]:
    names = tuple(n + "_actuator" for n in JOINT_NAMES)
    cfg.actuators = ActuatorSelector(entity=None, names=names)
    bias = EncoderBiasCfg(bias_range=bias_range)(ctx)
    manager = ActionManager(
        {"joint_pos": cfg},
        replace(ctx, shared={"encoder_bias": bias}),
        SceneEntityMap(actuator_names=names),
        {"joint_pos": {}},
    )
    term = manager.terms["joint_pos"]
    assert isinstance(term, SingleHandResidualEMAAction)
    term.sim["ctrl"] = torch.empty(ctx.num_envs, len(JOINT_NAMES))
    assert term.encoder_bias is bias
    return manager, term


def test_command_kerneldata_hold_transition_and_partial_reset():
    cmd = motion(first_frame_hold_prob=1.0, first_frame_hold_s=(0.04, 0.04))
    validate_kernel_data(cmd, context="pen command")
    ctx = runtime(cmd)
    cmd.reset(ctx, torch.arange(3), torch.ones(3, dtype=torch.bool))
    assert cmd.time_steps.tolist() == [-2, -2, -2]
    assert cmd.command.shape == (3, 89)
    assert cmd.joint_vel.count_nonzero() == 0
    frame = cmd.frame_ids.clone()
    for expected in (-1, 0):
        cmd.update(ctx)
        assert torch.equal(cmd.frame_ids, frame)
        cmd.advance(ctx)
        assert cmd.time_steps.tolist() == [expected] * 3
    assert not cmd.holding_first_frame.any()
    cmd.update(ctx)
    cmd.advance(ctx)
    assert torch.equal(cmd.frame_ids, frame + 1)
    other = cmd.time_steps[1:].clone()
    cmd.reset(ctx, torch.tensor([0]), torch.tensor([True]))
    torch.testing.assert_close(cmd.time_steps[1:], other)
    assert not ctx.sim_reset_requested.any()


def test_last_frame_snapshot_is_not_advanced_early():
    cmd = motion(first_frame_hold_prob=0.0)
    ctx = runtime(cmd)
    cmd.time_steps.copy_(cmd.trajectory_lengths - 2)
    cmd._publish()
    cmd.update(ctx)
    assert not cmd.reference_end.any()
    cmd.advance(ctx)
    assert not cmd.reference_end.any()  # trunc hook after advance must not fire
    last = cmd.frame_ids.clone()
    cmd.update(ctx)
    assert cmd.reference_end.all()  # final-frame action actually ran
    cmd.advance(ctx)
    assert cmd.reference_end.all()
    torch.testing.assert_close(cmd.frame_ids, last)


def test_residual_bias_raw_history_and_freeze_reset():
    cmd = motion(first_frame_hold_prob=0.0)
    ctx = runtime(cmd)
    manager, action = bind_action(
        SingleHandResidualEMAActionCfg(alpha=0.5, mask_prob=0),
        build(commands={"motion": cmd}),
        bias_range=(0.1, 0.1),
    )
    reference = cmd.joint_pos.clone()
    raw = torch.full((3, 20), 2.0)
    manager.process_actions(ctx, raw)
    result = action.sim["ctrl"]
    torch.testing.assert_close(result, reference + 0.3 - 0.1)  # scale then clip then EMA
    torch.testing.assert_close(action.current(), raw)
    manager.process_actions(ctx, torch.zeros_like(raw))
    torch.testing.assert_close(action.previous(), raw)
    bias = action.encoder_bias.clone()
    manager.reset(torch.tensor([0]))
    torch.testing.assert_close(action.encoder_bias, bias)
    torch.testing.assert_close(action.processed_action[0], torch.zeros(20))
    torch.testing.assert_close(action.processed_action[1], torch.full((20,), 0.15))
    assert not action.targets_valid[0]
    assert action.targets_valid[1]
    assert not action.raw_history.action_queue[0].any()
    freeze_manager, freeze = bind_action(
        SingleHandResidualEMAActionCfg(
            alpha=1.0, mask_prob=1.0, mask_num_dofs=20, mask_duration_min=2, mask_duration_max=2
        ),
        build(commands={"motion": cmd}),
    )
    ctx.common_steps.fill_(ctx.shared["disturbance_schedule"].full_strength_steps)
    freeze_manager.process_actions(ctx, torch.zeros(3, 20))
    first = freeze.sim["ctrl"].clone()
    cmd.joint_pos.add_(0.2)
    freeze_manager.process_actions(ctx, torch.ones(3, 20))
    second = freeze.sim["ctrl"].clone()
    torch.testing.assert_close(first, second)
    freeze_manager.process_actions(ctx, torch.ones(3, 20))
    third = freeze.sim["ctrl"].clone()
    assert not torch.equal(third, second)


def test_bound_action_retains_second_difference_history() -> None:
    cmd = motion(first_frame_hold_prob=0.0)
    ctx = runtime(cmd)
    manager, action = bind_action(SingleHandResidualEMAActionCfg(mask_prob=0.0), build(commands={"motion": cmd}))
    for value in (0.0, 1.0, 2.0):
        manager.process_actions(ctx, torch.full((3, 20), value))
    current, previous, older = action.current(), action.previous(), action.history(2)
    torch.testing.assert_close(current - 2 * previous + older, torch.zeros(3, 20))
    torch.testing.assert_close(previous, torch.ones(3, 20))
    manager.reset(torch.tensor([1]))
    assert not action.raw_history.action_queue[1].any()
    torch.testing.assert_close(action.current()[0], torch.full((20,), 2.0))


def test_partial_reference_publication_preserves_other_rows_and_action_alias():
    cmd = motion(first_frame_hold_prob=0.0)
    _, action = bind_action(SingleHandResidualEMAActionCfg(mask_prob=0), build(commands={"motion": cmd}))
    published = (
        "frame_ids",
        "holding_first_frame",
        "joint_pos",
        "joint_vel",
        "object_pose",
        "object_pose_w",
        "object_linvel_w",
        "object_angvel_w",
        "link_pos",
        "object_axis_points",
        "bounded_object_axis_points",
        "command",
    )
    before = {name: getattr(cmd, name).clone() for name in published}
    cmd.time_steps.add_(7)
    # Full publication is the reference result for the chosen rows.
    import copy

    expected = copy.deepcopy(cmd)
    expected._publish()
    torch.compile(cmd._publish, backend="eager", fullgraph=True)(torch.tensor([2, 0]))
    for name in published:
        actual = getattr(cmd, name)
        torch.testing.assert_close(actual[[2, 0]], getattr(expected, name)[[2, 0]])
        torch.testing.assert_close(actual[1], before[name][1])
    assert action.reference_joint_pos is cmd.joint_pos
    torch.testing.assert_close(action.reference_joint_pos, cmd.joint_pos)


def test_hooks_fullgraph_and_seeded_bias():
    cmd = motion(trajectory_sampling_mode="adaptive", first_frame_hold_prob=0.0)
    ctx = runtime(cmd)
    for name, args in (
        ("update", (ctx,)),
        ("advance", (ctx,)),
        ("reset", (ctx, torch.arange(3), torch.ones(3, dtype=torch.bool))),
    ):
        torch.compile(getattr(cmd, name), backend="eager", fullgraph=True)(*args)
    cfg = EncoderBiasCfg(bias_range=(-0.05, 0.05))
    one, two = cfg(build()), cfg(build())
    torch.testing.assert_close(one, two)
    assert one.abs().max() <= 0.05
    assert one.data_ptr() != two.data_ptr()


def test_adaptive_excludes_engine_errors_from_trials_and_failures() -> None:
    cmd = motion(trajectory_sampling_mode="adaptive", first_frame_hold_prob=0.0)
    ctx = runtime(cmd)
    cmd.trajectory_ids.zero_()
    cmd.elapsed_steps.fill_(40)
    cmd.time_steps.fill_(40)
    ctx.terminated.fill_(True)
    ctx.sim_failed.fill_(True)
    cmd.reset(ctx, torch.arange(3), torch.ones(3, dtype=torch.bool))
    assert cmd.pending_counts.sum() == 0
    assert cmd.pending_failures.sum() == 0
    # Mixed lanes still count valid episodes, excluding only the unstable lane.
    cmd.trajectory_ids.zero_()
    cmd.episode_start_steps.zero_()
    cmd.elapsed_steps.fill_(40)
    cmd.time_steps.fill_(40)
    ctx.sim_failed[1:] = False
    cmd.reset(ctx, torch.arange(3), torch.ones(3, dtype=torch.bool))
    assert cmd.pending_counts[0] == 2
    assert cmd.pending_failures.sum() == 2


def test_adaptive_survival_bins_and_score_updates():
    cmd = motion(trajectory_sampling_mode="adaptive", first_frame_hold_prob=0.0, adaptive_sampling_update_steps=1)
    ctx = runtime(cmd)
    cmd.trajectory_ids.zero_()
    cmd.episode_start_steps.zero_()
    cmd.time_steps.fill_(40)
    cmd.elapsed_steps.fill_(40)
    ctx.terminated[0] = True
    ctx.truncated[1:] = True
    cmd.reset(ctx, torch.arange(3), torch.ones(3, dtype=torch.bool))
    assert cmd.pending_counts[0] == 3
    assert cmd.pending_counts[1] == 3
    assert cmd.pending_failures[1] == 1
    assert cmd.pending_failures.sum() == 1
    cmd.advance(ctx)
    assert cmd.bin_failure_scores[1] > 0
    assert cmd.pending_counts.sum() == 0
    assert (cmd.time_steps <= cmd.trajectory_lengths).all()
