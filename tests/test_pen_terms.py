# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from motrix_env_core.manager.actions import ActionTerm, build_action
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.kernel_data import validate_kernel_data
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.mdp.action import JointPositionActionCfg

from wuji_mxlab.tasks.pen_spin.mdp.curriculums import DisturbanceScheduleCfg
from wuji_mxlab.tasks.pen_spin.mdp.events import reset_offsets, reset_to_reference_state
from wuji_mxlab.tasks.pen_spin.mdp.observations import ObjectPoseCamera, ObjectPoseCameraCfg
from wuji_mxlab.tasks.pen_spin.mdp.rewards import (
    action_rate_combined,
    joint_position_tracking_reward,
    link_position_tracking_reward,
    object_axis_point_tracking_reward,
    object_position_tracking_reward,
)
from wuji_mxlab.tasks.pen_spin.mdp.terminations import (
    object_position_error_exceeded,
    object_shaft_direction_error_exceeded,
)
from wuji_mxlab.tasks.pen_spin.motion import axis_points
from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import make_pen_cfg


@dataclass(frozen=True)
class MotionFixture:
    command: torch.Tensor
    object_pose: torch.Tensor
    object_pose_w: torch.Tensor
    wrist_pose_w: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    link_pos: torch.Tensor
    object_axis_points: torch.Tensor
    object_linvel_w: torch.Tensor
    object_angvel_w: torch.Tensor


def history_action(build: BuildContext, width: int) -> ActionTerm:
    cfg = JointPositionActionCfg(history_length=3, use_default_offset=False)
    model = {"ctrl_range": torch.tensor([[-1.0, 1.0]]).expand(width, -1)}
    return build_action(cfg, build, model=model, name="joint_pos", space=cfg.action_space(model=model))


def setup() -> tuple[BuildContext, ManagerContext]:
    n = 2
    identity = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(n, -1).clone()
    pose = torch.cat((torch.zeros(n, 3), identity), -1)
    motion = MotionFixture(
        command=torch.zeros(n, 89),
        object_pose=pose.clone(),
        object_pose_w=pose.clone(),
        wrist_pose_w=pose.clone(),
        joint_pos=torch.zeros(n, 20),
        joint_vel=torch.ones(n, 20),
        link_pos=torch.zeros(n, 21, 3),
        object_axis_points=axis_points(pose),
        object_linvel_w=torch.ones(n, 3),
        object_angvel_w=torch.ones(n, 3) * 2,
    )
    commands = {"motion": motion}
    build = BuildContext(
        cfg=SimpleNamespace(ctrl_dt=0.02, max_common_steps=400_000), actions={}, commands={}, num_envs=n, seed=1
    )
    ctx = ManagerContext(
        env_id=torch.arange(n),
        actions={"joint_pos": history_action(build, 20)},
        shared={"encoder_bias": torch.full((n, 20), 0.01), "disturbance_schedule": DisturbanceScheduleCfg()(build)},
        commands=commands,
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros(n, 1, dtype=torch.bool),
        terminated=torch.zeros(n, dtype=torch.bool),
        truncated=torch.zeros(n, dtype=torch.bool),
        sim_failed=torch.zeros(n, dtype=torch.bool),
        episode_steps=torch.zeros(n, dtype=torch.long),
        common_steps=torch.zeros((), dtype=torch.long),
        max_episode_steps=3000,
        rand=RandomSource(),
        reward=torch.zeros(n),
    )
    return build, ctx


def reset_writes(n: int = 1) -> dict[str, torch.Tensor]:
    return {
        "joint_position": torch.empty(n, 20),
        "joint_velocity": torch.empty(n, 20),
        "position": torch.empty(n, 1, 3),
        "rotation": torch.empty(n, 1, 4),
        "linear_velocity": torch.empty(n, 1, 3),
        "angular_velocity": torch.empty(n, 1, 3),
    }


def pose_inputs(n: int = 2) -> dict[str, torch.Tensor]:
    identity = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(n, -1)
    return {
        "palm_pos": torch.zeros(n, 3),
        "palm_quat": identity.clone(),
        "object_pos": torch.zeros(n, 3),
        "object_quat": identity.clone(),
    }


def clean_camera(build: BuildContext) -> ObjectPoseCamera:
    return ObjectPoseCameraCfg(
        history_length=3,
        bias_position_m=(0.0, 0.0),
        bias_orientation_rad=(0.0, 0.0),
        noise_position_m=(0.0, 0.0),
        noise_orientation_rad=(0.0, 0.0),
        lag_ticks=(1, 1),
        dropout_enter_prob=0.0,
    )(build).dispatch


def test_camera_one_tick_delay_and_full_batch_sample_after_partial_reset() -> None:
    build, ctx = setup()
    camera = clean_camera(build)
    validate_kernel_data(camera, context="camera")
    sim = pose_inputs()
    ids = torch.arange(2)
    camera.reset(ctx, ids)
    initial = camera.compute(ctx, **sim)
    sim["object_pos"][:, 0] = 0.05
    torch.testing.assert_close(camera.compute(ctx, **sim), initial)
    observed = camera.compute(ctx, **sim)
    assert not torch.equal(observed, initial)
    before = camera.history[0].clone()
    ids = torch.tensor([1])
    camera.reset(ctx, ids)
    sim["object_pos"][1, 0] = -0.025
    torch.testing.assert_close(camera.history[0], before)
    sim["object_pos"][0, 0] = 0.09
    first = camera.compute(ctx, **sim)
    measured = torch.cat((sim["object_pos"][ids], sim["object_quat"][ids]), -1)
    expected = axis_points(measured, camera.radius, bounded_scale_m=camera.bounded_scale_m)
    torch.testing.assert_close(first[ids], expected.flatten(1))
    torch.testing.assert_close(first[0], observed[0])
    assert camera.length.tolist() == [4, 1]
    torch.testing.assert_close(camera.history[0, 1:], before[:-1])


def test_rewards_axis_roll_invariance_and_termination_boundaries() -> None:
    build, ctx = setup()
    pose = pose_inputs()
    sim = dict(pose, joint_pos=torch.zeros(2, 20), link_pos=torch.zeros(2, 21, 3))
    position_inputs = {key: sim[key] for key in ("object_pos", "palm_pos", "palm_quat")}
    shaft_inputs = {key: sim[key] for key in ("object_quat", "palm_quat")}
    torch.testing.assert_close(object_position_tracking_reward(ctx, 0.05, **position_inputs), torch.ones(2))
    torch.testing.assert_close(object_axis_point_tracking_reward(ctx, 0.04, **pose), torch.ones(2))
    torch.testing.assert_close(
        joint_position_tracking_reward(ctx, 0.1, torch.ones(20), joint_pos=sim["joint_pos"]), torch.ones(2)
    )
    torch.testing.assert_close(
        link_position_tracking_reward(ctx, 0.025, **{key: sim[key] for key in ("link_pos", "palm_pos", "palm_quat")}),
        torch.ones(2),
    )
    sim["object_quat"][:] = torch.tensor([1.0, 0.0, 0.0, 0.0])  # roll shaft X180 doesn't matter
    torch.testing.assert_close(object_axis_point_tracking_reward(ctx, 0.04, **pose), torch.ones(2))
    assert not object_shaft_direction_error_exceeded(ctx, 1.0, **shaft_inputs).any()
    sim["object_quat"][:] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    assert object_shaft_direction_error_exceeded(ctx, 1.0, **shaft_inputs).all()
    sim["object_pos"][:, 0] = 0.051
    assert object_position_error_exceeded(ctx, 0.05, **position_inputs).all()
    sim["object_pos"][:, 0] = 0.05
    assert not object_position_error_exceeded(ctx, 0.05, **position_inputs).any()
    torch.testing.assert_close(
        object_position_tracking_reward(ctx, 0.05, **position_inputs), torch.full((2,), -1.0).exp()
    )
    assert object_shaft_direction_error_exceeded(ctx, torch.pi, **shaft_inputs).all()
    for cfg in make_pen_cfg().terminations.values():
        assert cfg(build).dispatch is not None


def test_raw_action_first_second_difference_and_reference_compact_reset() -> None:
    build, ctx = setup()
    state = ctx.actions["joint_pos"].raw_history
    state.action_queue[:, 0] = 3
    state.action_queue[:, 2] = 2
    state.action_queue[:, 1] = 0
    torch.testing.assert_close(action_rate_combined(ctx), torch.full((2,), 40.0))
    writes = reset_writes()
    offsets = reset_offsets(None, None)
    ctx.commands["motion"].object_pose_w[1, 0] = 0.02
    reset_to_reference_state(ctx, torch.tensor([1]), writes, offsets)
    torch.testing.assert_close(writes["position"][0, 0], torch.tensor([0.02, 0.0, 0.0]))
    torch.testing.assert_close(writes["joint_velocity"], torch.ones(1, 20))
    torch.testing.assert_close(writes["angular_velocity"], torch.full((1, 1, 3), 2.0))
    assert make_pen_cfg().events["reference"](build).write_declarations()

    def reset_compiled(ids: torch.Tensor) -> None:
        reset_to_reference_state(ctx, ids, writes, offsets)

    torch.compile(reset_compiled, backend="eager", fullgraph=True)(torch.tensor([1]))


def test_camera_dropout_caps_and_noise_fullgraph() -> None:
    # Other camera configurations specialize the same compute code object.
    torch._dynamo.reset()
    build, ctx = setup()
    camera = ObjectPoseCameraCfg(
        history_length=3, dropout_enter_prob=1.0, dropout_continue_prob=1.0, dropout_max_ticks=2
    )(build).dispatch
    sim = pose_inputs()
    ids = torch.arange(2)
    torch.compile(camera.reset, backend="eager", fullgraph=True)(ctx, ids)
    compiled = torch.compile(camera.compute, backend="eager", fullgraph=True)
    initial = compiled(ctx, **sim)
    assert not camera.holding.any()
    torch.testing.assert_close(compiled(ctx, **sim), initial)
    assert camera.holding.all()
    torch.testing.assert_close(compiled(ctx, **sim), initial)
    assert camera.hold_ticks.tolist() == [2, 2]
    out = compiled(ctx, **sim)
    assert not camera.holding.any()
    assert torch.isfinite(out).all()
