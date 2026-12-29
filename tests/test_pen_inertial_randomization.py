"""Coupled inertial sampling and real-backend effective-parameter contracts."""

from pathlib import Path

import pytest
import torch
from motrix_env_core.math.rotation import quat_to_mat

from wuji_mxlab.assets.inertia import principal_frame
from wuji_mxlab.tasks.pen_spin.mdp.randomization import (
    InertialSample,
    perturb_pseudo_inertia,
    unpack_inertia,
    write_fixed_inertial,
)


def _sample_pseudo_inertia(
    nominal_mass: torch.Tensor,
    nominal_com: torch.Tensor,
    nominal_inertia: torch.Tensor,
    *,
    generator: torch.Generator,
    alpha_range: tuple[float, float] = (0.0, 0.0),
    d_range: tuple[float, float] = (0.0, 0.0),
) -> InertialSample:
    """Independent uniform alpha and XYZ log-stretch per nominal batch cell.

    Tensors include the desired world/link batch dimensions; generator must
    match their device. Only the alpha/d parameters used by pen env_cfgs are
    exposed, not unsupported shear/translation configuration variants.
    """
    alpha = torch.empty_like(nominal_mass).uniform_(*alpha_range, generator=generator)
    stretch = torch.empty_like(nominal_com).uniform_(*d_range, generator=generator)
    return perturb_pseudo_inertia(nominal_mass, nominal_com, nominal_inertia, alpha, stretch)


def _pack_inertia(values: torch.Tensor) -> torch.Tensor:
    """Full symmetric COM matrix to the public LinkInertiaQuery layout."""
    return torch.stack(tuple(values[..., i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))), -1)


def test_density_scaling_preserves_com_and_full_inertia_orientation() -> None:
    mass = torch.tensor([0.03, 2.0], dtype=torch.float64)
    com = torch.tensor([[0.01, -0.02, 0.03], [-0.02, 0.01, 0.0]], dtype=torch.float64)
    inertia = torch.tensor([[3.0, 0.2, -0.1], [0.2, 4.0, 0.3], [-0.1, 0.3, 5.0]], dtype=torch.float64)
    inertia = inertia.expand(2, -1, -1).clone() * 0.001
    before = (mass.clone(), com.clone(), inertia.clone())
    sample = _sample_pseudo_inertia(
        mass,
        com,
        inertia,
        generator=torch.Generator().manual_seed(3),
        alpha_range=(0.5 * torch.log(torch.tensor(1.6)).item(),) * 2,
    )
    torch.testing.assert_close(sample.mass, mass * 1.6)
    torch.testing.assert_close(sample.com, com)
    torch.testing.assert_close(sample.inertia, inertia * 1.6)
    for value, original in zip((mass, com, inertia), before, strict=True):
        torch.testing.assert_close(value, original, rtol=0, atol=0)


def test_matches_installed_mjlab_upper_triangular_cholesky_law() -> None:
    # Independent reference: J'= (UL)(UL)^T, as installed mjlab dr/body.py.
    generator = torch.Generator().manual_seed(17)
    factor = torch.randn(64, 4, 4, generator=generator, dtype=torch.float64)
    pseudo = factor @ factor.mT + torch.eye(4, dtype=torch.float64)
    mass = pseudo[:, 3, 3]
    com = pseudo[:, :3, 3] / mass[:, None]
    sigma = pseudo[:, :3, :3] - mass[:, None, None] * com[:, :, None] * com[:, None, :]
    inertia = sigma.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None] * torch.eye(3) - sigma
    alpha = torch.empty(64, dtype=torch.float64).uniform_(-0.458, 0.203, generator=generator)
    stretch = torch.empty(64, 3, dtype=torch.float64).uniform_(-0.2, 0.2, generator=generator)
    actual = perturb_pseudo_inertia(mass, com, inertia, alpha, stretch)
    upper = torch.diag_embed(torch.cat((stretch.exp(), torch.ones(64, 1)), -1)) * alpha.exp()[:, None, None]
    changed = upper @ torch.linalg.cholesky(pseudo)
    expected = changed @ changed.mT
    expected_mass = expected[:, 3, 3]
    expected_com = expected[:, :3, 3] / expected_mass[:, None]
    expected_sigma = (
        expected[:, :3, :3] - expected_mass[:, None, None] * expected_com[:, :, None] * expected_com[:, None, :]
    )
    expected_inertia = expected_sigma.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None] * torch.eye(3) - expected_sigma
    torch.testing.assert_close(actual.mass, expected_mass)
    torch.testing.assert_close(actual.com, expected_com)
    torch.testing.assert_close(actual.inertia, expected_inertia)
    principal = torch.linalg.eigvalsh(actual.inertia)
    assert (principal > 0).all()
    assert (principal[:, 0] + principal[:, 1] > principal[:, 2]).all()
    torch.testing.assert_close(unpack_inertia(_pack_inertia(actual.inertia)), actual.inertia)


def test_sampling_is_reproducible_independent_and_bounded() -> None:
    mass = torch.ones(512, 2)
    com = torch.ones(512, 2, 3) * 0.01
    inertia = torch.eye(3).expand(512, 2, 3, 3)
    kwargs = dict(alpha_range=(-0.458, 0.203), d_range=(-0.2, 0.2))
    first = _sample_pseudo_inertia(mass, com, inertia, generator=torch.Generator().manual_seed(42), **kwargs)
    second = _sample_pseudo_inertia(mass, com, inertia, generator=torch.Generator().manual_seed(42), **kwargs)
    torch.testing.assert_close(first.mass, second.mass, rtol=0, atol=0)
    torch.testing.assert_close(first.inertia, second.inertia, rtol=0, atol=0)
    assert first.mass.min() >= torch.exp(torch.tensor(-0.916))
    assert first.mass.max() <= torch.exp(torch.tensor(0.406))
    assert (first.mass[:, 0] != first.mass[:, 1]).any()
    assert first.mass.std() > 0.1
    assert (first.com / com >= torch.exp(torch.tensor(-0.2))).all()
    assert (first.com / com <= torch.exp(torch.tensor(0.2))).all()


def test_hand_inertial_reset_couples_com_and_inertia_for_original_world_rows() -> None:
    from types import SimpleNamespace

    from motrix_env_core.manager.context import BuildContext

    from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import make_pen_cfg

    task = make_pen_cfg()
    ctx = BuildContext(cfg=task, actions={}, commands={}, num_envs=8, seed=42)
    cfg = task.shared["pen_physics"]
    first, second = cfg(ctx), cfg(ctx)
    torch.testing.assert_close(first.alpha, second.alpha, rtol=0, atol=0)
    torch.testing.assert_close(first.stretch, second.stretch, rtol=0, atol=0)
    ids = torch.tensor([7, 2])
    count = first.alpha.shape[1]
    mass = torch.ones(count)
    com = torch.full((count, 3), 0.01)
    inertia = torch.eye(3).expand(count, 3, 3)
    writes = {
        "mass": torch.empty(2, count),
        "com": torch.empty(2, count, 3),
        "moments": torch.empty(2, count, 3),
        "axes": torch.empty(2, count, 4),
    }
    for state in (first, task.for_play().shared["pen_physics"](ctx)):
        write_fixed_inertial(
            SimpleNamespace(shared={"pen_physics": state}),
            ids,
            nominal_mass=mass,
            nominal_com=com,
            nominal_inertia=_pack_inertia(inertia),
            sim_writes=writes,
        )
        rotation = quat_to_mat(writes["axes"])
        actual = _pack_inertia(rotation @ torch.diag_embed(writes["moments"]) @ rotation.mT)
        if state is first:
            expected = perturb_pseudo_inertia(mass, com, inertia, first.alpha[ids], first.stretch[ids])
            torch.testing.assert_close(writes["mass"], expected.mass)
            torch.testing.assert_close(writes["com"], expected.com)
            torch.testing.assert_close(actual, _pack_inertia(expected.inertia))
        else:
            torch.testing.assert_close(writes["mass"], mass.expand(2, -1))
            torch.testing.assert_close(writes["com"], com.expand(2, -1, -1))
            torch.testing.assert_close(actual, _pack_inertia(inertia).expand(2, -1, -1))


@pytest.mark.integration
def test_backend_applies_coupled_full_tensor_and_compact_reset(tmp_path: Path) -> None:
    from motrix_env_core.config.scene.base import SceneCfg
    from motrix_env_core.config.sim import SimCfg
    from motrix_env_core.sim import model, read, write
    from motrix_env_core.sim.selection.link import LinkSelector
    from motrix_env_motrixsim.runtime import MotrixSimBackend

    path = tmp_path / "pen-inertial.xml"
    path.write_text("""<mujoco><worldbody><body name="pen"><freejoint/>
      <inertial pos="0.01 0.002 -0.003" mass="0.03" fullinertia="0.001 0.002 0.0025 0.0001 0.0002 -0.0001"/>
      <geom type="cylinder" size="0.0075 0.09"/>
    </body></worldbody></mujoco>""")
    selection = LinkSelector(entity=None, names=("pen",))
    queries = {
        "mass": model.LinkMassQuery(selection=selection),
        "com": model.LinkCenterOfMassQuery(selection=selection),
        "inertia": model.LinkInertiaQuery(selection=selection),
    }
    backend = MotrixSimBackend(SceneCfg(file=path), SimCfg(gravity=(0, 0, 0)), 3)
    compiled_model = backend.compile_model(tuple(queries.values()))
    nominal = {name: query.resolve(compiled_model, context="inertial test") for name, query in queries.items()}
    sample = _sample_pseudo_inertia(
        nominal["mass"].expand(3, -1),
        nominal["com"].expand(3, -1, -1),
        unpack_inertia(nominal["inertia"]).expand(3, -1, -1, -1),
        generator=torch.Generator().manual_seed(9),
        alpha_range=(-0.458, 0.203),
        d_range=(-0.2, 0.2),
    )
    program = backend.compile_writes(
        {
            "mass": write.LinkMassWrite(selection=selection),
            "com": write.LinkComWrite(selection=selection),
            "moments": selection.write.principal_moments,
            "axes": selection.write.principal_axes,
        }
    )
    program.buffer("mass").copy_(sample.mass)
    program.buffer("com").copy_(sample.com)
    moments, axes = principal_frame(sample.inertia)
    program.buffer("moments").copy_(moments)
    program.buffer("axes").copy_(axes)
    program.execute(torch.tensor([2, 0]))
    reads = backend.compile_reads(
        {
            "mass": read.LinkMassQuery(selection=selection),
            "com": read.LinkCenterOfMassQuery(selection=selection),
            "inertia": read.LinkInertiaQuery(selection=selection),
        }
    )
    reads.execute()
    for name, expected in (("mass", sample.mass), ("com", sample.com), ("inertia", _pack_inertia(sample.inertia))):
        torch.testing.assert_close(reads[name][[2, 0]], expected[[2, 0]])
        torch.testing.assert_close(reads[name][1], nominal[name])
    # The model facts remain nominal despite effective writes.
    for name, query in queries.items():
        torch.testing.assert_close(query.resolve(compiled_model, context="after writes"), nominal[name])
