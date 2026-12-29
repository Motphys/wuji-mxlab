# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from motrix_env_core.manager.actions import ActionManager
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.observations import ObsTerm
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.manager.terms import BaseTerm
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.read import (
    JointPositionQuery,
    LinkQuaternionQuery,
    SimDataQuery,
)
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES
from wuji_mxlab.tasks.reorient.mdp.actions import JointPositionOffsetEMAActionCfg
from wuji_mxlab.tasks.reorient.mdp.cage import CageStateCfg
from wuji_mxlab.tasks.reorient.mdp.commands import InHandReorientCommandCfg
from wuji_mxlab.tasks.reorient.mdp.curriculums import DisturbanceCfg
from wuji_mxlab.tasks.reorient.mdp.observations import (
    goal_rot_err_6d_from_quats,
    normalized_joint_pos,
)
from wuji_mxlab.tasks.reorient.mdp.randomization import FixedPhysicsCfg
from wuji_mxlab.tasks.reorient.mdp.rewards import (
    TargetDifferencePenaltyCfg,
    action_rate_combined,
    action_sat_hinge,
    hand_pose_penalty,
    hold_escalation,
    orientation_alignment,
    tolerance_linear,
)
from wuji_mxlab.tasks.reorient.reorient_terms import policy_group, value_group


def setup_terms() -> tuple[BuildContext, ManagerContext, ActionManager]:
    build = BuildContext(
        cfg=SimpleNamespace(ctrl_dt=0.02, max_episode_steps=2500, max_common_steps=150_000),
        actions={},
        commands={},
        num_envs=2,
        seed=1,
    )
    action_cfg = JointPositionOffsetEMAActionCfg(
        default_joint_pos=(0.0,) * 20,
        lower_limits=(-1.0,) * 20,
        upper_limits=(1.0,) * 20,
        history_length=3,
        ema_alpha=1.0,
        warmup_time_s=0.0,
    )
    command = InHandReorientCommandCfg()(build)
    commands = {"reorient": command}
    build = BuildContext(cfg=build.cfg, actions={}, commands=commands, num_envs=2, seed=1)
    manager = ActionManager(
        {"joint_pos": action_cfg},
        build,
        SceneEntityMap(
            entities={"robot": EntityNames(actuators={name: name for name in JOINT_NAMES})}, actuator_names=JOINT_NAMES
        ),
        {"joint_pos": {"ctrl_range": torch.tensor([[-1.0, 1.0]] * 20)}},
    )
    manager.terms["joint_pos"].sim["ctrl"] = torch.empty(2, 20)
    build = BuildContext(cfg=build.cfg, actions=manager.terms, commands=commands, num_envs=2, seed=1)
    quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(2, -1).clone()
    sim = {
        "joint_pos": torch.zeros(2, 20),
        "dof_vel": torch.ones(2, 20),
        "object_quat": quat.clone(),
        "palm_quat": quat.clone(),
        "friction": torch.tensor([[[0.5, 0.0, 0.0], [3.0, 0.0, 0.0]]]).expand(2, -1, -1),
        "mass": torch.full((2, 1), 1.4),
        "kp": torch.full((2, 20), 1.2),
        "kd": torch.full((2, 20), 0.8),
        "damp": torch.zeros(2, 20),
        "size": torch.tensor([[1.0, 1.1, 1.2]]).expand(2, -1),
        "tag_quat": quat[:, None].clone(),
        "object_pos": torch.tensor([[1.0, 2.0, 3.0]]).expand(2, -1).clone(),
        "tag_pos": torch.tensor([[[1.0, 1.0, 1.0]]]).expand(2, -1, -1).clone(),
        "tip_pos": torch.ones(2, 5, 3),
        "linear_velocity": torch.full((2, 3), 2.0),
        "object_angvel": torch.full((2, 3), 3.0),
    }
    ctx = ManagerContext(
        env_id=torch.arange(2),
        actions=manager.terms,
        commands=build.commands,
        shared={"disturbance": DisturbanceCfg()(build), "cage": CageStateCfg()(build)},
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros(2, 1, dtype=torch.bool),
        terminated=torch.zeros(2, dtype=torch.bool),
        truncated=torch.zeros(2, dtype=torch.bool),
        sim_failed=torch.zeros(2, dtype=torch.bool),
        episode_steps=torch.zeros(2, dtype=torch.long),
        common_steps=torch.zeros((), dtype=torch.long),
        max_episode_steps=2500,
        rand=RandomSource(),
        reward=torch.zeros(2),
    )
    command.sim.update(sim)
    return build, ctx, manager


def invoke(term: BaseTerm, ctx: ManagerContext) -> torch.Tensor:
    return term.dispatch(
        ctx,
        *term.args,
        **{
            key: (ctx.commands["reorient"].sim[key] if isinstance(value, SimDataQuery) else value)
            for key, value in term.kwargs.items()
        },
    )


def critic_terms(build: BuildContext) -> dict[str, ObsTerm]:
    physics = FixedPhysicsCfg(
        actuator_names=JOINT_NAMES,
        nominal_kp=(1.0,) * 20,
        nominal_damping=(1.0,) * 20,
        geom_names=("palm", "tip"),
        nominal_friction=((1.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
    )
    terms = value_group(physics).to_dict()
    terms["dr_params"].params.update(
        nominal_mass=torch.ones(1), nominal_size=torch.ones(3), nominal_damp=torch.zeros(20)
    )
    return {name: cfg(build) for name, cfg in terms.items()}


def test_policy_field_order_and_clean_value_frame() -> None:
    build, ctx, manager = setup_terms()
    manager.process_actions(ctx, torch.full((2, 20), 0.4))
    ctx.episode_steps.add_(1)
    manager.process_actions(ctx, torch.full((2, 20), 0.8))
    ctx.commands["reorient"].sim["joint_pos"].fill_(0.2)
    policy = policy_group(corruption=False).to_dict()
    result = torch.cat([invoke(cfg(build), ctx) for cfg in policy.values()], dim=1)
    assert result.shape == (2, 69)
    torch.testing.assert_close(result[:, :20], torch.full((2, 20), 0.2 / 1.000001))
    torch.testing.assert_close(result[:, 20:40], torch.full((2, 20), -0.2 / 1.000001))
    torch.testing.assert_close(result[:, 40:43], torch.tensor([[0.0, 1.0, 2.0]]).expand(2, -1))
    torch.testing.assert_close(result[:, 43:49], torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]).expand(2, -1))
    torch.testing.assert_close(result[:, 49:], torch.full((2, 20), 0.4))  # previous, not current .8
    cage = ctx.shared["cage"]
    cage.counter[:] = torch.tensor([0.5, 1.5]) * cage.max_outside_steps
    critic = {name: invoke(term, ctx) for name, term in critic_terms(build).items()}
    torch.testing.assert_close(critic["dr_params"], torch.tensor([1.0, 1.4, 1.2, 0.8, 0.0, 1.1]).expand(2, -1))
    torch.testing.assert_close(critic["cage_progress"][:, 0], torch.tensor([0.5, 1.0]))
    torch.testing.assert_close(cage.progress, torch.tensor([0.5, 1.5]))
    shared = ("joint_position", "joint_target_error", "object_position", "goal_rotation", "previous_action")
    torch.testing.assert_close(torch.cat([critic[name] for name in shared], dim=1), result)
    torch.testing.assert_close(critic["joint_offset"], torch.full((2, 20), 0.2))
    torch.testing.assert_close(critic["joint_velocity"], torch.ones(2, 20))
    torch.testing.assert_close(
        torch.cat((critic["object_position_current"], critic["goal_rotation_current"]), dim=1), result[:, 40:49]
    )
    torch.testing.assert_close(
        torch.cat((critic["object_linear_velocity"], critic["object_angular_velocity"]), dim=1),
        torch.tensor([[2.0] * 3 + [3.0] * 3]).expand(2, -1),
    )
    torch.testing.assert_close(
        critic["fingertip_position"].reshape(2, 5, 3), torch.tensor([5.0, 5.0, 2.5]).expand(2, 5, 3)
    )


def test_tag_frame_rotation_and_last_two_rows_not_first_two() -> None:
    half = 2.0**-0.5
    z90 = torch.tensor([[0.0, 0.0, half, half]])
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    error = goal_rot_err_6d_from_quats(z90, identity, identity)
    torch.testing.assert_close(error, torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 1.0]]), atol=1e-6, rtol=0)
    # Tag rotates error into local frame: X180 with tag Z90 becomes Y180.
    error = goal_rot_err_6d_from_quats(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), identity, z90)
    torch.testing.assert_close(error, torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, -1.0]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        normalized_joint_pos(torch.tensor([-2.0, 2.0]), torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 1.0])),
        torch.tensor([-1.0, 1.0]),
    )


def test_core_rewards_and_switch_step_source_semantics() -> None:
    build, ctx, _ = setup_terms()
    values = tolerance_linear(torch.tensor([-0.1, 0.1, 0.3, 1.3]), (0.0, 0.2), 1.0)
    torch.testing.assert_close(values, torch.tensor([0.9, 1.0, 0.9, 0.0]))
    torch.testing.assert_close(
        orientation_alignment(ctx, 0.2, 3.14159, object_quat=ctx.commands["reorient"].sim["object_quat"]), torch.ones(2)
    )
    ctx.commands["reorient"].sim["joint_pos"].fill_(0.5)
    torch.testing.assert_close(
        hand_pose_penalty(ctx, joint_pos=ctx.commands["reorient"].sim["joint_pos"]), torch.full((2,), 5.0)
    )
    command = ctx.commands["reorient"]
    command.in_success_window[:] = torch.tensor([True, False])
    command.within_threshold.fill_(True)
    command.reward_hold_counter_snapshot.fill_(49)
    torch.testing.assert_close(hold_escalation(ctx), torch.tensor([49.0, 0.0]))
    for cfg in (
        FuncRewardCfg(
            func=orientation_alignment,
            weight=1.0,
            params={
                "bound": 0.2,
                "margin": 3.14159,
                "object_quat": LinkQuaternionQuery(selection=LinkSelector(entity=None, names="cube")),
            },
        ),
        FuncRewardCfg(
            func=hand_pose_penalty,
            weight=-1.0,
            params={"joint_pos": JointPositionQuery(selection=JointSelector(entity=None, names=JOINT_NAMES))},
        ),
        FuncRewardCfg(func=hold_escalation, weight=4.694),
    ):
        term = cfg(build)
        assert invoke(term, ctx).shape == (2,)


def test_processed_target_hf_history_is_pure_and_resettable() -> None:
    build, ctx, manager = setup_terms()
    hf = TargetDifferencePenaltyCfg(order=2, weight=-30.0)(build).dispatch
    for raw in (0.2, 0.6):
        manager.process_actions(ctx, torch.full((2, 20), raw))
        hf.update(ctx)
        assert not hf.compute(ctx).any()
        ctx.episode_steps.add_(1)
    manager.process_actions(ctx, torch.full((2, 20), -0.2))
    hf.update(ctx)
    # Processed targets .1,.3,-.1 -> jerk -.6, not raw jerk -1.2.
    expected = torch.full((2,), 20 * 0.6**2)
    torch.testing.assert_close(hf.compute(ctx), expected)
    torch.testing.assert_close(hf.compute(ctx), expected)  # read does not advance
    ctx.episode_steps.add_(1)
    manager.reset(torch.tensor([0]))
    hf.reset(ctx, torch.tensor([0]))
    ctx.episode_steps[0] = 0
    assert hf.compute(ctx)[0] == 0
    assert hf.compute(ctx)[1].item() == pytest.approx(expected[1].item())
    for raw, expected_other in [(0.0, 0.5), (0.4, 0.1), (-0.2, -0.5)]:
        manager.process_actions(ctx, torch.full((2, 20), raw))
        hf.update(ctx)
        expected_first = 0.0 if ctx.episode_steps[0] < 2 else 20 * 0.5**2
        torch.testing.assert_close(hf.compute(ctx), torch.tensor([expected_first, 20 * expected_other**2]))
        ctx.episode_steps.add_(1)


@pytest.mark.integration
def test_inductor_preserves_two_distinct_processed_targets() -> None:
    build, ctx, manager = setup_terms()
    hf = TargetDifferencePenaltyCfg(order=2, weight=-30.0)(build).dispatch
    update = torch.compile(hf.update, backend="inductor", fullgraph=True)
    # EMA targets .1, .3, -.1 give a second difference of -.6, not a first difference of -.4.
    for raw, expected in ((0.2, 0.0), (0.6, 0.0), (-0.2, 7.2)):
        manager.process_actions(ctx, torch.full((2, 20), raw))
        update(ctx)
        torch.testing.assert_close(hf.compute(ctx), torch.full((2,), expected))
        ctx.episode_steps.add_(1)


def test_observations_and_rewards_fullgraph_with_noise() -> None:
    build, ctx, _ = setup_terms()
    policy = [cfg(build) for cfg in policy_group().to_dict().values()]
    critic = critic_terms(build)
    hf = TargetDifferencePenaltyCfg(order=2, weight=-30.0)(build).dispatch

    def observe() -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        hf.update(ctx)
        reward = (
            orientation_alignment(ctx, 0.2, 3.14159, object_quat=ctx.commands["reorient"].sim["object_quat"])
            + hf.compute(ctx)
            + hold_escalation(ctx)
        )
        return (
            torch.cat([invoke(term, ctx) for term in policy], dim=1),
            {name: invoke(term, ctx) for name, term in critic.items()},
            reward,
        )

    policy_out, value_out, reward = torch.compile(observe, fullgraph=True, backend="eager")()
    assert torch.isfinite(policy_out).all() and torch.isfinite(reward).all()
    for name, value in value_out.items():
        torch.testing.assert_close(value, invoke(critic[name], ctx))
    # Sensor noise/injection must leave target-error and raw-action channels clean.
    # Uniform noise is applied by the manager after dispatch, not by the raw term.
    torch.testing.assert_close(policy_out[:, :20], value_out["joint_position"])
    assert not torch.equal(policy_out[:, 43:49], value_out["goal_rotation"])
    torch.testing.assert_close(policy_out[:, 20:40], value_out["joint_target_error"])
    torch.testing.assert_close(policy_out[:, 49:], value_out["previous_action"])


def test_raw_rate_and_saturation_use_unclamped_action_history() -> None:
    build, ctx, manager = setup_terms()
    for raw in (0.2, 0.6, 1.5):
        manager.process_actions(ctx, torch.full((2, 20), raw))
    torch.testing.assert_close(action_rate_combined(ctx), torch.full((2,), 20 * (0.9**2 + 0.5**2)))
    torch.testing.assert_close(action_sat_hinge(ctx, 0.9, 2.0), torch.full((2,), 20 * 0.6**2))
    manager.reset(torch.tensor([0]))
    manager.process_actions(ctx, torch.tensor([[-0.9] * 20, [-5.0] * 20]))
    torch.testing.assert_close(action_rate_combined(ctx)[0], torch.tensor(2 * 20 * 0.9**2))
    torch.testing.assert_close(action_sat_hinge(ctx, 0.9, 2.0), torch.tensor([0.0, 80.0]))


@pytest.mark.parametrize("step,scale", [(1, 0.2), (7500, 0.2), (13500, 0.2), (22500, 0.5), (37500, 1.0), (50000, 1.0)])
def test_processed_target_ramp_and_partial_reset(step: int, scale: float) -> None:
    build, ctx, manager = setup_terms()
    terms = [
        TargetDifferencePenaltyCfg(order=k, weight=-1.0, ramp_fractions=(0.05, 0.25))(build).dispatch for k in (1, 2)
    ]
    ctx.common_steps.fill_(step - 1)
    for i, raw in enumerate((0.2, 0.6, -0.2)):
        ctx.episode_steps.fill_(i)
        manager.process_actions(ctx, torch.full((2, 20), raw))
        for term in terms:
            term.update(ctx)
        if not i:
            assert not terms[0].compute(ctx).any()
    for term, delta in zip(terms, (0.4, 0.6), strict=True):
        torch.testing.assert_close(term.compute(ctx), torch.full((2,), 20 * delta**2 * scale))
        term.reset(ctx, torch.tensor([1]))
    ctx.episode_steps.copy_(torch.tensor([3, 0]))
    manager.process_actions(ctx, torch.zeros(2, 20))
    for term, delta in zip(terms, (0.1, 0.5), strict=True):
        term.update(ctx)
        torch.testing.assert_close(term.compute(ctx), torch.tensor([20 * delta**2 * scale, 0.0]))


def test_metrics_preserve_action_history_and_reset_only_selected_lanes() -> None:
    from wuji_mxlab.tasks.reorient.mdp import metrics

    _, ctx, manager = setup_terms()
    manager.process_actions(ctx, torch.ones(2, 20))
    torch.testing.assert_close(metrics.action_delta_rms(ctx), torch.ones(2))
    torch.testing.assert_close(metrics.target_delta_abs_mean(ctx), torch.zeros(2))
    manager.reset(torch.tensor([1]))
    ctx.episode_steps[0] = 1
    manager.process_actions(ctx, torch.full((2, 20), -0.5))
    torch.testing.assert_close(metrics.action_delta_rms(ctx), torch.tensor([1.5, 0.5]))
    torch.testing.assert_close(metrics.action_jerk_rms(ctx), torch.tensor([2.5, 0.5]))
    torch.testing.assert_close(metrics.target_delta_abs_mean(ctx), torch.tensor([0.75, 0.0]))


def test_quality_metrics_contact_limits_and_velocity_snapshot() -> None:
    from wuji_mxlab.tasks.reorient.mdp import metrics

    build, ctx, _ = setup_terms()
    contacts = torch.zeros(2, 10)
    contacts[0, :3] = 1
    torch.testing.assert_close(
        metrics.fingertip_contact_count(ctx, tip_contact_found=contacts), torch.tensor([2.0, 0.0])
    )
    bounds = torch.tensor([[[-10.0, 2.0], [-1.0, 1.0]], [[-5.0, 5.0], [-2.0, 2.0]]])
    effort = torch.tensor([[9.0, -0.91], [-4.0, 1.8]])
    torch.testing.assert_close(
        metrics.torque_saturation_ratio(ctx, actuator_force=effort, force_range=bounds), torch.tensor([0.5, 0.0])
    )
    ctx.shared["start_velocity"] = metrics.VelocitySnapshotCfg()(build)
    v = torch.ones(2, 20)
    metrics.snapshot_velocity(ctx, ctx.env_id, velocity=v)
    v[1].add_(2.0)
    torch.testing.assert_close(metrics.joint_acceleration_fd_rms(ctx, velocity=v), torch.tensor([0.0, 100.0]))
    torch.testing.assert_close(metrics.joint_vel_rms(ctx, velocity=v), torch.tensor([1.0, 3.0]))
    palm = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    torch.testing.assert_close(
        metrics.cube_height_above_palm(ctx, palm_pos=torch.zeros(2, 3), palm_quat=palm, object_pos=torch.ones(2, 3)),
        torch.tensor([1.0, -1.0]),
    )
    ctx.shared["cage"].counter[1] = 0.5
    torch.testing.assert_close(metrics.cage_escape_frequency(ctx), torch.tensor([0.0, 1.0]))
