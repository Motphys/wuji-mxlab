# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from motrix_env_core.base import EnvCfg
from motrix_env_core.config.scene.base import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.sim import model, read, write
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_motrixsim.runtime import MotrixSimBackend

from wuji_mxlab.tasks.pen_spin.mdp.randomization import write_pen_contact_params
from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import contact_event, make_pen_cfg
from wuji_mxlab.tasks.pen_spin.sensors import PEN_CONTACT_GEOMS


def test_contact_declarations_scales_bounds_and_play() -> None:
    task = make_pen_cfg()
    events = task.events
    cfg = events["contact_params_cover"]
    assert isinstance(cfg, FuncEventCfg)
    assert isinstance(cfg.params["nominal_response"], model.GeomContactResponseQuery)
    assert isinstance(cfg.params["nominal_impedance"], model.GeomContactImpedanceQuery)
    assert isinstance(cfg.params["response"], write.GeomContactResponseWrite)
    assert isinstance(cfg.params["impedance"], write.GeomContactImpedanceWrite)
    ctx = BuildContext(cfg=EnvCfg(), actions={}, commands={}, num_envs=128, seed=19)
    key = cfg.params["scale_key"]
    scales = task.shared[key](ctx)
    runtime = SimpleNamespace(shared={key: scales})
    response = torch.empty(2, 3, 2)
    impedance = torch.empty(2, 3, 5)
    nominal_response = torch.tensor([[0.02, 1.5]]).expand(3, -1)
    nominal_impedance = torch.tensor([[0.9, 0.95, 0.001, 0.5, 2.0]]).expand(3, -1)

    def reset(ids: torch.Tensor) -> None:
        write_pen_contact_params(
            runtime,
            ids,
            response=response,
            impedance=impedance,
            nominal_response=nominal_response,
            nominal_impedance=nominal_impedance,
            scale_key=key,
        )

    torch.compile(reset, backend="eager", fullgraph=True)(torch.tensor([7, 2]))
    torch.testing.assert_close(response, nominal_response[None] * scales[[7, 2], None, :2])
    torch.testing.assert_close(scales, task.shared[key](ctx))
    pad = task.shared["contact_params_pad"](ctx)
    assert not torch.equal(scales[:, 1], pad[:, 1])
    for group, width in ((scales, (2.0, 6.78)), (pad, (1.0, 2.62))):
        # Recover the original timeconstant draw from the compensated solver parameters.
        time_scale = group[:, 0] * group[:, 1]
        assert ((1 <= time_scale) & (time_scale <= 2)).all()
        assert group[:, 0].max() > 2
        assert (
            (group[:, 1:] >= torch.tensor([0.467, width[0], 0.3]))
            & (group[:, 1:] <= torch.tensor([1.333, width[1], 1.0]))
        ).all()


@pytest.mark.parametrize("names", [(), ("a", "a")])
def test_contact_target_boundary(names: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="nonempty unique"):
        contact_event(names, "contact_params_pad")


@pytest.mark.integration
@pytest.mark.parametrize("enabled", [True, False])
def test_real_pen_backend_write_readback_and_fixed_partial_reset(enabled: bool) -> None:
    task = make_pen_cfg()
    if not enabled:
        task = task.for_play()
    env = ManagerEnv(task, num_envs=3, seed=19)
    env.reset()
    backend = env.sim
    selection = GeomSelector(entity=None, names=PEN_CONTACT_GEOMS)
    object_selection = GeomSelector(entity=None, names=("cube", "A_top", "A_bottom"))
    reader = backend.compile_reads(
        {
            "response": read.GeomContactResponseQuery(selection=selection),
            "impedance": read.GeomContactImpedanceQuery(selection=selection),
            "object_response": read.GeomContactResponseQuery(selection=object_selection),
            "object_impedance": read.GeomContactImpedanceQuery(selection=object_selection),
        }
    )
    queries = {
        "response": model.GeomContactResponseQuery(selection=selection),
        "impedance": model.GeomContactImpedanceQuery(selection=selection),
        "object_response": model.GeomContactResponseQuery(selection=object_selection),
        "object_impedance": model.GeomContactImpedanceQuery(selection=object_selection),
    }
    metadata = backend.compile_model(queries.values())
    expected = {
        key: query.resolve(metadata, context=key)[None].expand(3, -1, -1).clone() for key, query in queries.items()
    }
    if enabled:
        build = BuildContext(cfg=task, actions={}, commands={}, num_envs=3, seed=19)
        for key, suffix in (("contact_params_cover", "_cover_col"), ("contact_params_pad", "_tip_sensor_col")):
            scales = task.shared[key](build)
            indices = [
                i
                for i, name in enumerate(PEN_CONTACT_GEOMS)
                if name.endswith(suffix) or (key == "contact_params_cover" and name == "right_palm_cover_hull_col")
            ]
            expected["response"][:, indices] *= scales[:, None, :2]
            expected["impedance"][:, indices, 0] *= scales[:, None, 3]
            expected["impedance"][:, indices, 2] *= scales[:, None, 2]

    def check_readback() -> None:
        reader.execute()
        for name, value in expected.items():
            torch.testing.assert_close(reader[name], value)

    check_readback()
    env.step(torch.zeros(3, 20))
    env.reset(torch.tensor([2, 0]))
    check_readback()


@pytest.mark.integration
def test_real_backend_invalid_impedance_keeps_previous_effective_values(tmp_path: Path) -> None:
    path = tmp_path / "contact.xml"
    path.write_text('<mujoco><worldbody><geom name="g" type="sphere" size=".1"/></worldbody></mujoco>')
    backend = MotrixSimBackend(SceneCfg(file=path), SimCfg(), 2)
    selection = GeomSelector(entity=None, names=("g",))
    output = backend.compile_writes({"impedance": write.GeomContactImpedanceWrite(selection=selection)})
    reader = backend.compile_reads({"impedance": read.GeomContactImpedanceQuery(selection=selection)})
    valid = torch.tensor([0.6, 0.95, 0.0017, 0.5, 2.0])
    output.buffer("impedance").copy_(valid)
    output.execute()
    reader.execute()
    torch.testing.assert_close(reader["impedance"], valid.expand(2, 1, 5))
    output.buffer("impedance")[..., 2] = -1
    output.execute()
    reader.execute()
    torch.testing.assert_close(reader["impedance"], valid.expand(2, 1, 5))
