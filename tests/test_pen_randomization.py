# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.kernel_data import validate_kernel_data

from wuji_mxlab.tasks.pen_spin.mdp.randomization import PenPhysics, PenPhysicsCfg, write_pen_physics
from wuji_mxlab.tasks.pen_spin.mdp.rewards import finger_self_collision_penalty, pen_self_collision_indices
from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import make_pen_cfg
from wuji_mxlab.tasks.pen_spin.sensors import PEN_CONTACT_GEOMS, SELF_CONTACT_PAIRS


def build(n: int = 128) -> tuple[PenPhysicsCfg, BuildContext, PenPhysics]:
    task = make_pen_cfg()
    cfg = task.shared["pen_physics"]
    ctx = BuildContext(cfg=task, actions={}, commands={}, num_envs=n, seed=19)
    return cfg, ctx, cfg(ctx)


def test_source_pen_dr_bounds_and_reproducibility() -> None:
    cfg, ctx, state = build()
    validate_kernel_data(state, context="pen physics")
    torch.testing.assert_close(state.kp, cfg(ctx).kp)
    baseline = torch.tensor(cfg.nominal_kp)
    assert ((state.kp / baseline >= 0.9) & (state.kp / baseline <= 1.1)).all()
    baseline_kd = torch.tensor(cfg.nominal_damping)
    assert ((state.damping / baseline_kd >= 0.8) & (state.damping / baseline_kd <= 1.1)).all()
    assert ((state.friction[..., 0] >= 0.35) & (state.friction[..., 0] <= 1.4)).all()
    assert ((state.friction[..., 1] >= 0.0025) & (state.friction[..., 1] <= 0.01)).all()
    torch.testing.assert_close(state.friction[..., 2], torch.full((128, len(PEN_CONTACT_GEOMS)), 0.0001))
    assert state.com[..., 0].abs().max() <= 0.04
    assert state.com[..., 1:].abs().max() <= 0.0005
    assert state.kp[:, 0].unique().numel() > 1
    off = ctx.cfg.for_play().shared["pen_physics"](ctx)
    torch.testing.assert_close(off.kp, baseline.expand(128, -1))
    assert not off.com.any()
    torch.testing.assert_close(off.friction[..., 0], torch.full((128, len(PEN_CONTACT_GEOMS)), 0.7))


def test_pinning_one_draw_preserves_other_parameters_and_global_rng() -> None:
    cfg, ctx, initial = build(n=8)
    before = torch.random.get_rng_state()
    cfg.kp_log_uniform_scale = (1.0, 1.0)
    cfg.mass_seed_offset += 1
    changed = cfg(ctx)
    assert torch.equal(torch.random.get_rng_state(), before)
    torch.testing.assert_close(changed.kp, torch.tensor(cfg.nominal_kp).expand_as(changed.kp))
    assert not torch.equal(changed.mass_scale, initial.mass_scale)
    assert torch.equal(changed.damping, initial.damping)
    assert torch.equal(changed.com, initial.com)
    assert torch.equal(changed.radius, initial.radius)
    assert torch.equal(changed.effort_scale, initial.effort_scale)


def test_pen_physics_compact_writes_and_collision_logical_merge() -> None:
    _, _, state = build(n=4)
    ids = torch.tensor([3, 1])
    writes = {key: torch.empty_like(getattr(state, key)[ids]) for key in ("kp", "damping", "friction", "com")}
    ctx = SimpleNamespace(shared={"pen_physics": state})
    write_pen_physics(ctx, ids, writes)
    for key, value in writes.items():
        torch.testing.assert_close(value, getattr(state, key)[ids])

    def reset(selected: torch.Tensor) -> None:
        write_pen_physics(ctx, selected, writes)

    torch.compile(reset, backend="eager", fullgraph=True)(ids)
    indices = pen_self_collision_indices()
    collision = torch.zeros(2, len(SELF_CONTACT_PAIRS))

    def activate(lane: int, geom: str) -> None:
        pair = ("right_palm_collision", geom)
        collision[lane, SELF_CONTACT_PAIRS.index(pair)] = 1

    activate(0, "right_finger1_link4_col")
    activate(0, "right_finger1_tip_sensor_col")
    activate(1, "right_finger1_link1_col")
    activate(1, "right_finger1_link2_col")
    activate(1, "right_finger1_link3_col")
    activate(1, "right_finger1_tip_sensor_col")
    runtime = SimpleNamespace()
    torch.testing.assert_close(
        finger_self_collision_penalty(runtime, indices, pen_self_pairs=collision), torch.tensor([1.0, 3.0])
    )


@pytest.mark.parametrize("contacts", ["single", "all", "mixed"])
def test_pen_self_collision_counts_logical_links(contacts: str) -> None:
    """Count each touched L2/L3/distal link once, including both pair endpoints."""
    if contacts == "single":
        collision = torch.eye(len(SELF_CONTACT_PAIRS))
    elif contacts == "all":
        collision = torch.stack((torch.zeros(len(SELF_CONTACT_PAIRS)), torch.ones(len(SELF_CONTACT_PAIRS))))
    else:
        generator = torch.Generator().manual_seed(19)
        collision = torch.randint(-1, 2, (17, len(SELF_CONTACT_PAIRS)), generator=generator).float()

    expected = []
    for row in collision:
        touched = {
            geom.replace("_tip_sensor_col", "_link4_col")
            for value, pair in zip(row, SELF_CONTACT_PAIRS, strict=True)
            if value > 0
            for geom in pair
            if geom
            in {
                f"right_finger{finger}_{part}_col"
                for finger in range(1, 6)
                for part in ("link2", "link3", "link4", "tip_sensor")
            }
        }
        expected.append(float(len(touched)))

    indices = pen_self_collision_indices()
    runtime = SimpleNamespace()
    result = finger_self_collision_penalty(runtime, indices, pen_self_pairs=collision)
    torch.testing.assert_close(result, torch.tensor(expected), rtol=0, atol=0)
    compiled = torch.compile(finger_self_collision_penalty, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(runtime, indices, pen_self_pairs=collision), result, rtol=0, atol=0)
    if contacts == "all":
        torch.testing.assert_close(result, torch.tensor([0.0, 15.0]), rtol=0, atol=0)


@pytest.mark.integration
def test_real_pen_startup_writes_and_self_contact_query() -> None:
    train = make_pen_cfg()
    cfg = train.for_play()
    cfg.shared["pen_physics"] = train.shared["pen_physics"]
    cfg.rewards["finger_collision"].weight = -1
    env = ManagerEnv(cfg, num_envs=2, seed=19)
    env.reset()
    physics = env._manager_context.shared["pen_physics"]
    snapshot = physics.kp.clone()
    assert physics.kp.shape == (2, 20)
    for _ in range(3):
        state = env.step(torch.zeros(2, 20))
        assert torch.isfinite(state.reward).all()
    reads = env.sim.compile_reads({"pen_self_pairs": cfg.rewards["finger_collision"].params["pen_self_pairs"]})
    reads.execute()
    assert reads.view("pen_self_pairs").shape == (2, len(SELF_CONTACT_PAIRS))
    env.reset(torch.tensor([1]))
    torch.testing.assert_close(physics.kp, snapshot)
