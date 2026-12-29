"""Coupled dimensions keep the physical pen assembly and inertia consistent."""

from types import SimpleNamespace

import pytest
import torch
from motrix_env_core.manager.context import BuildContext

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import HAND_CAPSULE_GEOMS
from wuji_mxlab.tasks.pen_spin.mdp.randomization import (
    pen_inertia,
    write_hand_capsule_sizes,
    write_pen_dimensions,
)
from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import make_pen_cfg


def test_fixed_dimensions_compact_rows_marker_pose_and_inertia() -> None:
    build = BuildContext(cfg=None, actions={}, commands={}, num_envs=8, seed=19)
    task = make_pen_cfg()
    cfg = task.shared["pen_physics"]
    one, two = cfg(build), cfg(build)
    torch.testing.assert_close(one.radius, two.radius)
    torch.testing.assert_close(one.length, two.length)
    torch.testing.assert_close(one.mass_scale, two.mass_scale)
    radius, length = one.radius, one.length
    assert ((radius >= 0.007) & (radius <= 0.008)).all()
    assert ((length >= 0.205) & (length <= 0.265)).all()
    geometry = torch.tensor(
        [
            [0.00745, 0.089, 0, 0, 0, 0, 0, 0.70710678, 0, 0.70710678],
            [0.009, 0.009, 0.018, -0.107, 0, 0, 0, 0.70710678, 0, 0.70710678],
            [0.009, 0.009, 0.018, 0.107, 0, 0, 0, 0.70710678, 0, 0.70710678],
        ]
    )
    writes = {
        "sizes": torch.empty(2, 3, 3),
        "poses": torch.empty(2, 3, 7),
        "mass": torch.empty(2, 1),
        "moments": torch.empty(2, 1, 3),
        "axes": torch.empty(2, 1, 4),
    }
    ids = torch.tensor([7, 2])
    write_pen_dimensions(
        SimpleNamespace(shared={"pen_physics": one}),
        ids,
        nominal_sizes=geometry[:, :3],
        nominal_poses=geometry[:, 3:],
        nominal_mass=torch.tensor([0.03]),
        writes=writes,
    )
    torch.testing.assert_close(writes["sizes"][:, 1:], geometry[None, 1:, :3].expand(2, -1, -1))
    torch.testing.assert_close(writes["poses"][:, :, 3:], geometry[None, :, 6:].expand(2, -1, -1))
    torch.testing.assert_close(writes["poses"][:, 2, 0] - writes["poses"][:, 1, 0] + 0.036, length[ids])
    inertia = writes["moments"][:, 0]
    assert (inertia > 0).all()
    assert (inertia[:, 0] <= inertia[:, 1] + inertia[:, 2]).all()
    off = task.for_play().shared["pen_physics"](build)
    torch.testing.assert_close(off.length, torch.full((8,), 0.25))
    torch.testing.assert_close(off.radius, torch.full((8,), 0.0149 / 2))
    reference = pen_inertia(torch.tensor(0.03), torch.tensor(0.0149 / 2), torch.tensor(0.25))
    torch.testing.assert_close(
        reference[:3], torch.tensor([1.170436155011558e-6, 0.00019457895725948811, 0.00019457895725948811])
    )


def test_hand_capsule_scale_is_world_fixed_and_shared() -> None:
    build = BuildContext(cfg=None, actions={}, commands={}, num_envs=32, seed=19)
    cfg = make_pen_cfg().shared["robot_geom_size"]
    nominal = torch.tensor([[0.01, 0.02, 0.0], [0.012, 0.008, 0.0]])
    sizes = torch.empty(2, 2, 3)
    ids = torch.tensor([23, 4])
    scale = cfg(build)
    torch.testing.assert_close(scale, cfg(build))
    assert 0.97 <= scale.min() < 1 < scale.max() <= 1.03
    ctx = SimpleNamespace(shared={"robot_geom_size": scale})
    write_hand_capsule_sizes(ctx, ids, nominal=nominal, sizes=sizes)
    torch.testing.assert_close(sizes, nominal * scale[ids])


@pytest.mark.integration
def test_real_pen_dimensions_reset_and_play() -> None:
    from motrix_env_core.manager.env import ManagerEnv
    from motrix_env_core.sim.read import GeomPositionQuery, LinkInertiaQuery, LinkMassQuery
    from motrix_env_core.sim.selection.geom import GeomSelector
    from motrix_env_core.sim.selection.link import LinkSelector

    env = ManagerEnv(make_pen_cfg(), num_envs=4, seed=19)
    env.reset()

    def hand_sizes(task: ManagerEnv) -> torch.Tensor:
        return torch.stack(
            [
                torch.from_numpy(
                    task.sim._model.get_geom(f"right_finger{finger}_link{link}_col")
                    .get_size_override(task.sim._data)
                    .copy()
                )
                for finger in range(1, 6)
                for link in range(1, 4)
            ],
            dim=1,
        )

    size_query = GeomSelector(entity=None, names=HAND_CAPSULE_GEOMS).default_size
    base = size_query.resolve(env.sim.compile_model([size_query]), context="hand sizes")[:, :2]
    hand = hand_sizes(env)
    ratios = hand / base
    assert 0.97 <= ratios.min() < ratios.max() <= 1.03
    assert ratios[:, 0, 0].unique().numel() > 1
    torch.testing.assert_close(ratios, ratios[:, :1, :1].expand_as(ratios))
    query = {
        "mass": LinkMassQuery(selection=LinkSelector(entity=None, names=("cube",))),
        "inertia": LinkInertiaQuery(selection=LinkSelector(entity=None, names=("cube",))),
        "markers": GeomPositionQuery(selection=GeomSelector(entity=None, names=("A_bottom", "A_top"))),
    }
    reads = env.sim.compile_reads(query)
    reads.execute()
    before = {key: reads[key].clone() for key in reads.keys}
    assert not torch.equal(before["inertia"][0], before["inertia"][1])
    # Inspect native override buffers here because world poses legitimately
    # change on episode reset, while the sampled local geometry must not.
    native_geoms = [env.sim._model.get_geom(name) for name in ("cube", "A_bottom", "A_top")]
    sizes = [torch.from_numpy(geom.get_size_override(env.sim._data).copy()) for geom in native_geoms]
    distances = (before["markers"][:, 1] - before["markers"][:, 0]).norm(dim=-1)
    env.reset(torch.tensor([3, 1]))
    torch.testing.assert_close(hand_sizes(env), hand)
    reads.execute()
    for key in ("mass", "inertia"):
        torch.testing.assert_close(reads[key], before[key])
    for geom, expected in zip(native_geoms, sizes, strict=True):
        torch.testing.assert_close(torch.from_numpy(geom.get_size_override(env.sim._data)), expected)
    torch.testing.assert_close((reads["markers"][:, 1] - reads["markers"][:, 0]).norm(dim=-1), distances)
    state = env.step(torch.zeros(4, 20))
    assert torch.isfinite(state.reward).all()
    play = ManagerEnv(make_pen_cfg().for_play(), num_envs=2, seed=19)
    play.reset()
    torch.testing.assert_close(hand_sizes(play), base.expand(2, -1, -1))
    playback = play.sim.compile_reads(query)
    playback.execute()
    torch.testing.assert_close(playback["mass"], torch.full((2, 1), 0.03))
    nominal = pen_inertia(torch.tensor(0.03), torch.tensor(0.0149 / 2), torch.tensor(0.25))
    torch.testing.assert_close(playback["inertia"], nominal.expand(2, 1, 6))
    torch.testing.assert_close(
        (playback["markers"][:, 1] - playback["markers"][:, 0]).norm(dim=-1), torch.full((2,), 0.214)
    )
