# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch
from motrix_env_core.math.quaternion import mul, rotate_vector
from test_pen_terms import clean_camera, reset_writes, setup

from wuji_mxlab.tasks.pen_spin.mdp.curriculums import DisturbanceScheduleCfg
from wuji_mxlab.tasks.pen_spin.mdp.events import reset_offsets, reset_to_reference_state
from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import make_pen_cfg, make_single_axis_pen_cfg


@pytest.mark.parametrize(
    "step,strength", [(0, 0.0), (39_999, 0.0), (40_000, 0.0), (140_000, 0.5), (240_000, 1.0), (300_000, 1.0)]
)
def test_control_step_schedule(step: int, strength: float) -> None:
    _, ctx = setup()
    ctx.common_steps.fill_(step)
    actual = ctx.shared["disturbance_schedule"].strength(ctx.common_steps)
    torch.testing.assert_close(actual, torch.tensor(strength))


@pytest.mark.parametrize("sign", [-1, 1])
def test_official_axial_transform_degrees_camera_and_compact_reset(sign: int) -> None:
    build, ctx = setup()
    ctx.common_steps.fill_(240_000)
    offsets = reset_offsets(
        axial_slide_range_m=(sign * 0.02, sign * 0.02),
        roll_range_deg=(sign * 20.0, sign * 20.0),
    )
    motion = ctx.commands["motion"]
    # A rotated/translated wrist prevents accidentally treating local as world.
    s = math.sqrt(0.5)
    motion.wrist_pose_w[:] = torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, s, s])
    motion.object_pose[:] = torch.tensor([0.1, 0.2, 0.3, 0.0, s, 0.0, s])
    wrist, local = motion.wrist_pose_w, motion.object_pose
    motion.object_pose_w[:, :3] = wrist[:, :3] + rotate_vector(wrist[:, 3:], local[:, :3])
    motion.object_pose_w[:, 3:] = mul(wrist[:, 3:], local[:, 3:])
    ids = torch.tensor([1])
    writes = reset_writes()
    reset_to_reference_state(ctx, ids, writes, offsets)
    # Local Y90 sends the shaft toward -Z. Check the world write and the camera read independently.
    position = torch.tensor([0.1, 0.2, 0.3 - sign * 0.02])
    half = math.radians(sign * 10)
    rotation = torch.tensor([s * math.sin(half), s * math.cos(half), -s * math.sin(half), s * math.cos(half)])
    torch.testing.assert_close(writes["position"][:, 0], wrist[ids, :3] + rotate_vector(wrist[ids, 3:], position[None]))
    torch.testing.assert_close(writes["rotation"][:, 0], mul(wrist[ids, 3:], rotation[None]))
    torch.testing.assert_close(writes["linear_velocity"][:, 0], motion.object_linvel_w[ids])
    torch.testing.assert_close(writes["angular_velocity"][:, 0], motion.object_angvel_w[ids])

    measured = motion.object_pose_w.clone()
    measured[ids] = torch.cat((writes["position"][:, 0], writes["rotation"][:, 0]), -1)
    camera = clean_camera(build)
    camera.reset(ctx, ids)
    camera.compute(
        ctx,
        object_pos=measured[:, :3],
        object_quat=measured[:, 3:],
        palm_pos=wrist[:, :3],
        palm_quat=wrist[:, 3:],
    )
    torch.testing.assert_close(camera.history[1, 0], torch.cat((position, rotation)))
    assert camera.length[1] == 1 and camera.age[1] == 0


def test_reset_rng_once_per_selected_row() -> None:
    _, ctx = setup()
    ctx.common_steps.fill_(240_000)
    ids = torch.tensor([1, 0])
    motion = ctx.commands["motion"]
    motion.object_pose_w[:, 0] = torch.tensor([0.1, 0.2])
    original = motion.object_pose_w.clone()
    writes = reset_writes(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(99)
        expected = torch.rand(2, 2)
        after_pair = torch.random.get_rng_state()
        torch.manual_seed(99)
        reset_to_reference_state(ctx, ids, writes, reset_offsets())
        assert torch.equal(torch.random.get_rng_state(), after_pair)
    torch.testing.assert_close(writes["position"][:, 0, 0], original[ids, 0] + expected[:, 0] * 0.04 - 0.02)
    angle = expected[:, 1] * math.radians(40) - math.radians(20)
    torch.testing.assert_close(writes["rotation"][:, 0, 0], torch.sin(angle / 2))
    torch.testing.assert_close(motion.object_pose_w, original)


def test_reset_curriculum_fullgraph_phase() -> None:
    build, ctx = setup()
    ctx.shared["disturbance_schedule"] = DisturbanceScheduleCfg(initial_control_steps=40_000)(build)
    offsets = reset_offsets((0.02, 0.02), (0.0, 0.0))
    writes = reset_writes()
    ids = torch.tensor([1])
    reset = torch.compile(reset_to_reference_state, backend="eager", fullgraph=True)
    for step, slide in [(0, 0.0), (100_000, 0.01), (200_000, 0.02)]:
        ctx.common_steps.fill_(step)
        reset(ctx, ids, writes, offsets)
        assert ctx.common_steps.item() == step
        assert writes["position"][0, 0, 0].item() == pytest.approx(slide)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"warmup_frac": -1},
        {"warmup_frac": 0.5, "full_frac": 0.5},
        {"warmup_frac": 0.5, "full_frac": 0.4},
        {"warmup_frac": True},
        {"full_frac": 1.5},
        {"initial_control_steps": 1.5},
        {"initial_control_steps": True},
        {"initial_control_steps": -1},
    ],
)
def test_invalid_schedule(kwargs):
    build, _ = setup()
    with pytest.raises(ValueError):
        DisturbanceScheduleCfg(**kwargs)(build)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"roll_range_deg": (20.0, -20.0)},
        {"axial_slide_range_m": (0.0, float("nan"))},
        {"axial_slide_range_m": None},
        {"roll_range_deg": None},
    ],
)
def test_invalid_reset_pose_config(kwargs: dict[str, int | float | tuple[float, float] | None]) -> None:
    with pytest.raises(ValueError):
        reset_offsets(**kwargs)


def test_multi_axis_control_step_boundaries() -> None:

    build, ctx = setup()
    cfg = make_pen_cfg()
    cfg.max_common_steps = 80_000
    schedule = cfg.shared["disturbance_schedule"](replace(build, cfg=cfg))
    for step, expected in (
        (7_999, 0.0),
        (8_000, 0.0),
        (8_001, 1 / 40_000),
        (28_000, 0.5),
        (47_999, 1 - 1 / 40_000),
        (48_000, 1.0),
        (48_001, 1.0),
    ):
        ctx.common_steps.fill_(step)
        torch.testing.assert_close(schedule.strength(ctx.common_steps), torch.tensor(expected))


def test_eval_disables_perturbations() -> None:

    build, ctx = setup()
    ids = torch.tensor([1])
    for cfg in (make_pen_cfg(), make_single_axis_pen_cfg()):
        play = cfg.for_play()
        writes = reset_writes()
        schedule = play.shared["disturbance_schedule"](replace(build, cfg=play))
        ctx.shared["disturbance_schedule"] = schedule
        ctx.common_steps.fill_(schedule.full_strength_steps)
        before = torch.random.get_rng_state()
        reset_to_reference_state(ctx, ids, writes, play.events["reference"].params["offsets"])
        assert torch.equal(torch.random.get_rng_state(), before)
        torch.testing.assert_close(
            torch.cat((writes["position"][:, 0], writes["rotation"][:, 0]), -1),
            ctx.commands["motion"].object_pose_w[ids],
        )
        assert play.actions["joint_pos"].mask_prob == 0


def test_action_and_endpoint_reset_share_clock_without_double_increment(monkeypatch) -> None:
    from test_pen_state import bind_action, build, motion, runtime

    from wuji_mxlab.tasks.pen_spin.mdp.actions import SingleHandResidualEMAActionCfg

    cmd = motion()
    ctx = build(commands={"motion": cmd})
    manager, action = bind_action(SingleHandResidualEMAActionCfg(mask_prob=1.0), ctx)
    runtime_ctx = runtime(cmd)
    ctx.cfg.max_common_steps = 20
    runtime_ctx.shared["disturbance_schedule"] = DisturbanceScheduleCfg(
        warmup_frac=0.5, full_frac=0.6, initial_control_steps=9
    )(ctx)
    offsets = reset_offsets((0.02, 0.02), (0.0, 0.0))
    writes = reset_writes()
    cmd.object_pose_w.zero_()
    cmd.object_pose_w[:, 6] = 1
    monkeypatch.setattr(torch, "rand_like", lambda t: torch.full_like(t, 0.25))
    runtime_ctx.common_steps.fill_(1)  # Effective step 10: mask still disabled.
    manager.process_actions(runtime_ctx, torch.zeros(3, 20))
    assert not action.mask_active.any()
    assert runtime_ctx.common_steps.item() == 1
    runtime_ctx.common_steps.add_(1)  # Framework commits the transition before reset.
    ids = torch.tensor([1])
    manager.reset(ids)
    reset_to_reference_state(runtime_ctx, ids, writes, offsets)
    assert writes["position"][0, 0, 0].item() == pytest.approx(0.01)
    manager.process_actions(runtime_ctx, torch.zeros(3, 20))
    assert action.mask_active.all()
    assert runtime_ctx.common_steps.item() == 2


def test_action_mask_draws_are_per_environment_not_shared(monkeypatch) -> None:
    from test_pen_state import bind_action, build, motion, runtime

    from wuji_mxlab.tasks.pen_spin.mdp.actions import SingleHandResidualEMAActionCfg

    cmd = motion()
    ctx = build(commands={"motion": cmd})
    manager, action = bind_action(SingleHandResidualEMAActionCfg(mask_prob=1.0), ctx)
    calls = []

    def draws(tensor):
        calls.append(tuple(tensor.shape))
        return torch.tensor([0.1, 0.7, 0.2]) if tensor.ndim == 1 else torch.ones_like(tensor)

    monkeypatch.setattr(torch, "rand_like", draws)
    runtime_ctx = runtime(cmd)
    runtime_ctx.common_steps.fill_(140_000)
    manager.process_actions(runtime_ctx, torch.zeros(3, 20))
    assert calls == [(3,), (3, 20), (3,)]
    assert action.mask_active.tolist() == [True, False, True]
    assert runtime_ctx.common_steps.item() == 140_000


@pytest.mark.parametrize("budget", [1, 80_000, 160_000])
def test_fractional_schedule_follows_per_lane_budget(budget: int) -> None:
    build, ctx = setup()
    cfg = make_pen_cfg()
    cfg.max_common_steps = budget
    schedule = cfg.shared["disturbance_schedule"](replace(build, cfg=cfg))
    for step in (0, budget // 4, budget // 2, budget, budget + 1):
        ctx.common_steps.fill_(step)
        expected = min(1.0, max(0.0, (step / budget - 0.1) / 0.5))
        assert schedule.strength(ctx.common_steps).item() == pytest.approx(expected)
