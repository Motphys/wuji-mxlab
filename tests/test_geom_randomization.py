"""Startup primitive scaling, reset persistence and nominal play geometry."""

import pytest
import torch
from motrix_env_core.manager.env import ManagerEnv

from wuji_mxlab.tasks.reorient.reorient_env_cfg import make_reorient_cfg


@pytest.mark.integration
def test_geometry_groups_are_world_fixed_and_play_is_nominal() -> None:
    cfg = make_reorient_cfg()
    env = ManagerEnv(cfg, num_envs=8, seed=42)
    env.reset()
    from motrix_env_core.manager.context import BuildContext

    fixed = env.cfg.shared["physics"](
        BuildContext(cfg=env.cfg, actions=env.action_terms, commands=env.command_terms, num_envs=env.num_envs, seed=42)
    )
    scale = fixed.geom_sizes
    assert (scale[:, 0] >= 0.85).all() and (scale[:, 0] <= 1.15).all()
    # A single shared scale per world for the selected finger capsule group.
    finger = scale[:, 1:, 0]
    assert (finger >= 0.97).all() and (finger <= 1.03).all()
    torch.testing.assert_close(finger, finger[:, :1].expand_as(finger))
    ratio = env.state.obs.value[:, -7:-6]
    torch.testing.assert_close(ratio, scale[:, 0])
    before = ratio.clone()
    env.step(torch.zeros(8, 20))
    env.reset(torch.tensor([7, 2]))
    env.compute_observation(env.state)
    torch.testing.assert_close(env.state.obs.value[:, -7:-6], before, rtol=0, atol=0)
    play = ManagerEnv(cfg.for_play(), num_envs=2, seed=42)
    play.reset()
    torch.testing.assert_close(play.state.obs.value[:, -7:-6], torch.ones(2, 1))
    assert not play.action_terms["joint_pos"].encoder_bias.any()


@pytest.mark.integration
def test_cube_and_hand_dynamics_surface_groups_and_partial_reset() -> None:
    from motrix_env_core.sim import model, read
    from motrix_env_core.sim.selection.geom import GeomSelector

    from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import HAND_CONTACT_GEOMS, HAND_COVER_GEOMS

    cfg = make_reorient_cfg()
    env = ManagerEnv(cfg, num_envs=8, seed=42)
    env.reset()
    dyn = cfg.events["dynamics"].params
    surfaces = cfg.events["surfaces"].params
    links = dyn["mass"].selection
    joint = dyn["armature"].selection
    geoms = surfaces["response"].selection
    friction = GeomSelector(entity=None, names=HAND_CONTACT_GEOMS)
    queries = {
        "mass": read.LinkMassQuery(selection=links),
        "inertia": read.LinkInertiaQuery(selection=links),
        "armature": read.JointArmatureQuery(selection=joint),
        "response": read.GeomContactResponseQuery(selection=geoms),
        "impedance": read.GeomContactImpedanceQuery(selection=geoms),
        "friction": read.GeomFrictionQuery(selection=friction),
    }
    nominal = {
        "mass": model.LinkMassQuery(links),
        "inertia": model.LinkInertiaQuery(links),
        "armature": model.JointArmatureQuery(joint),
        "response": model.GeomContactResponseQuery(geoms),
        "impedance": model.GeomContactImpedanceQuery(geoms),
        "friction": model.GeomFrictionQuery(friction),
    }
    metadata = env.sim.compile_model(nominal.values())
    base = {k: q.resolve(metadata, context=k) for k, q in nominal.items()}
    reads = env.sim.compile_reads(queries)
    reads.execute()
    before = {key: reads[key].clone() for key in queries}
    ratio = before["mass"] / base["mass"]
    assert 0.4 <= ratio[:, :-1].min() < ratio[:, :-1].max() <= 1.5
    assert 0.4 <= ratio[:, -1].min() < ratio[:, -1].max() <= 1.6
    torch.testing.assert_close(before["inertia"][:, -1], base["inertia"][-1] * ratio[:, -1:], atol=1e-10, rtol=1e-5)
    # Native writes silently ignore invalid principal moments. Every link should
    # actually change, with the original principal frame still diagonalizing it.
    indices = [[0, 3, 4], [3, 1, 5], [4, 5, 2]]
    nominal = base["inertia"][:-1, indices].double()
    actual = before["inertia"][:, :-1, indices].double()
    assert (actual != nominal).any(dim=(-2, -1)).all()
    _, axes = torch.linalg.eigh(nominal)
    local = axes.mT @ actual @ axes
    moments = local.diagonal(dim1=-2, dim2=-1)
    torch.testing.assert_close(local, torch.diag_embed(moments), atol=1e-10, rtol=1e-5)
    assert (2 * moments.amax(-1) <= moments.sum(-1)).all()
    for key, bounds in (("armature", (0.75, 1.3)), ("friction", (0.55, 1.45))):
        scale = before[key] / base[key]
        if key == "friction":
            torch.testing.assert_close(scale[..., 1:], torch.ones_like(scale[..., 1:]))
            scale = scale[..., 0]
        assert bounds[0] <= scale.min() < scale.max() <= bounds[1]
        assert scale.std(0).gt(0).all()
    split = len(HAND_COVER_GEOMS)
    scaled = torch.cat(
        (before["response"] / base["response"], (before["impedance"] / base["impedance"])[..., [2, 0]]), dim=-1
    )
    for group, lo, hi in ((scaled[:, :split], 2.0, 5.0), (scaled[:, split:], 1.0, 2.0)):
        torch.testing.assert_close(group, group[:, :1].expand_as(group))
        assert (group >= torch.tensor([1.0, 0.8, lo, 0.5])).all() and (group <= torch.tensor([2.0, 1.2, hi, 1.0])).all()
    assert not torch.equal(scaled[:, 0, 1], scaled[:, -1, 1])
    poses = env._reset_manager.program.buffer("surface_jitter.params['poses']")
    first = poses.clone()
    ref = cfg.events["surface_jitter"].params["nominal_pose"].resolve(env._model, context="surface")
    for _ in range(3):
        env.reset(torch.tensor([6, 1]))
        assert (poses[..., :3] - ref[:, :3]).abs().max() <= 0.000501
        torch.testing.assert_close(poses[..., 3:], ref[None, :, 3:].expand_as(poses[..., 3:]))
        torch.testing.assert_close(poses[[0, 2]], first[[0, 2]])
        assert not torch.equal(poses[[6, 1]], first[[6, 1]])
    reads.execute()
    for key in queries:
        torch.testing.assert_close(reads[key], before[key], atol=1e-10, rtol=1e-5)
    play = ManagerEnv(cfg.for_play(), num_envs=2, seed=42)
    play.reset()
    actual = play.sim.compile_reads(queries)
    actual.execute()
    for key in queries:
        torch.testing.assert_close(actual[key], base[key].expand_as(actual[key]), atol=1e-10, rtol=1e-5)
