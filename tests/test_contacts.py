# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from itertools import combinations
from types import SimpleNamespace

import pytest
import torch
from motrix_env_core.sim.read import SimDataQuery

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import ASSET_DIR, HAND_CAPSULE_GEOMS, expanded_hand_scene
from wuji_mxlab.tasks.reorient.mdp.rewards import (
    finger_self_collision_indices,
    finger_self_collision_penalty,
    palm_detach_reward,
    tip_slide_penalty,
)
from wuji_mxlab.tasks.reorient.reorient_env_cfg import ReorientEnvCfg, make_reorient_cfg
from wuji_mxlab.tasks.reorient.sensors import GEOMS, build_contact_sensors


def metadata() -> dict:
    return json.loads((ASSET_DIR / "metadata.json").read_text())


def test_hand_contact_groups_and_task_specific_calibration() -> None:
    limits = metadata()["reorient_constants"]["HAND2_REORIENT_ACTUATOR_FORCE_LIMITS"]
    for task in ("pen_spin", "reorient"):
        scene = expanded_hand_scene(ASSET_DIR / f"hand2/mjcf/{task}.xml")
        defaults = {
            d.get("class"): d.find("geom").attrib for d in scene.findall(".//default") if d.find("geom") is not None
        }
        palm = scene.find(".//body[@name='right_palm_link']")
        geoms = {g.get("name"): defaults.get(g.get("class"), {}) | g.attrib for g in palm.iter("geom")}
        assert {n for n, g in geoms.items() if g.get("type") == "capsule"} == set(HAND_CAPSULE_GEOMS)
        for name in GEOMS:
            g = geoms[name]
            if task == "pen_spin" and name.endswith("_link1_col"):
                expected = (0, 0)
            elif name.endswith("_cover_col"):
                expected = (8, 0x7FFFFFF5)
            else:
                expected = (2, 0x7FFFFFF7)
            assert (int(g["contype"]), int(g["conaffinity"])) == expected
            assert int(g.get("condim", 3)) == (4 if task == "pen_spin" else 3)
        assert len(scene.findall("contact/exclude")) == 15
        assert len([n for n in geoms if n and n.startswith("jig_table_col_")]) == (5 if task == "pen_spin" else 0)
        for actuator in scene.findall("actuator/position"):
            name = actuator.attrib["joint"]
            joint = scene.find(f"worldbody//joint[@name='{name}']")
            assert joint.get("actuatorfrcrange") == actuator.get("forcerange")
            assert float(actuator.attrib["forcerange"].split()[1]) == limits[name]


def _contact_queries(cfg: ReorientEnvCfg) -> dict[str, SimDataQuery]:
    return {
        key: value
        for name in ("tip_slide", "palm_detach", "finger_collision")
        for key, value in cfg.rewards[name].params.items()
        if isinstance(value, SimDataQuery)
    }


def test_contact_declarations_and_source_formula_reductions() -> None:
    data = metadata()
    sensors = build_contact_sensors(data)
    queries = _contact_queries(make_reorient_cfg())
    assert len(sensors) == 46
    assert len(queries["tip_contact_found"].selection.names) == 10
    assert len(queries["palm_contact_found"].selection.names) == 21
    assert len(queries["distal_contact_found"].selection.names) == 20
    assert len(queries["finger_self_pairs"].selection.pairs) == 820
    ctx = SimpleNamespace(
        sim={
            "tip_contact_found": torch.zeros(2, 10),
            "tip_site_linvel": torch.zeros(2, 15),
            "object_linvel": torch.zeros(2, 3),
            "palm_contact_found": torch.zeros(2, 21),
            "distal_contact_found": torch.zeros(2, 20),
            "finger_self_pairs": torch.zeros(2, 820),
        }
    )
    ctx.sim["tip_contact_found"][0, :2] = 1  # both geoms same finger count only once
    ctx.sim["tip_site_linvel"][0, :3] = torch.tensor([3.0, 4.0, 0.0])
    torch.testing.assert_close(
        tip_slide_penalty(
            ctx, 0.0, **{key: ctx.sim[key] for key in ("object_linvel", "tip_contact_found", "tip_site_linvel")}
        ),
        torch.tensor([5.0, 0.0]),
    )
    ctx.sim["distal_contact_found"][:, 0] = 1
    ctx.sim["palm_contact_found"][1, 0] = 1
    torch.testing.assert_close(
        palm_detach_reward(
            ctx, distal_contact_found=ctx.sim["distal_contact_found"], palm_contact_found=ctx.sim["palm_contact_found"]
        ),
        torch.tensor([1.0, 0.0]),
    )
    indices = finger_self_collision_indices()
    # Palm vs first finger primary counts one, two finger primaries count two.
    ctx.sim["finger_self_pairs"][0, 0] = 1
    ctx.sim["finger_self_pairs"][1, len(GEOMS) - 1] = 1
    torch.testing.assert_close(
        finger_self_collision_penalty(ctx, indices, finger_self_pairs=ctx.sim["finger_self_pairs"]),
        torch.tensor([1.0, 2.0]),
    )

    def evaluate() -> torch.Tensor:
        return (
            tip_slide_penalty(
                ctx, 0.0, **{key: ctx.sim[key] for key in ("object_linvel", "tip_contact_found", "tip_site_linvel")}
            )
            + palm_detach_reward(
                ctx,
                distal_contact_found=ctx.sim["distal_contact_found"],
                palm_contact_found=ctx.sim["palm_contact_found"],
            )
            + finger_self_collision_penalty(ctx, indices, finger_self_pairs=ctx.sim["finger_self_pairs"])
        )

    torch.compile(evaluate, backend="eager", fullgraph=True)()


def test_sparse_contact_count_matches_unique_primary_geom_count() -> None:
    generator = torch.Generator().manual_seed(43)
    collision = torch.rand(73, 820, generator=generator) < 0.025
    indices = finger_self_collision_indices()
    ctx = SimpleNamespace(sim={"finger_self_pairs": collision})
    expected = torch.zeros(73)
    # Build a per-primary reference without the optimized adjacency table.
    pairs = tuple(combinations(GEOMS, 2))
    for primary in (name for name in GEOMS if "finger" in name):
        expected += collision[:, [i for i, pair in enumerate(pairs) if primary in pair]].any(-1).float()
    torch.testing.assert_close(
        finger_self_collision_penalty(ctx, indices, finger_self_pairs=ctx.sim["finger_self_pairs"]),
        expected,
        rtol=0,
        atol=0,
    )


@pytest.mark.integration
def test_real_hand_contact_sensors_compile_query_and_step() -> None:
    from motrix_env_core.manager.env import ManagerEnv

    cfg = make_reorient_cfg().for_play()
    env = ManagerEnv(cfg, num_envs=2, seed=2)
    env.reset()
    for _ in range(3):
        state = env.step(torch.zeros(2, 20))
        assert torch.isfinite(state.reward).all()
    reads = env.sim.compile_reads(_contact_queries(cfg))
    reads.execute()
    assert reads.view("tip_contact_found").shape == (2, 10)
    assert reads.view("palm_contact_found").shape == (2, 21)
    assert reads.view("distal_contact_found").shape == (2, 20)
    assert reads.view("tip_site_linvel").shape == (2, 15)
    assert reads.view("finger_self_pairs").shape == (2, 820)
    assert torch.isfinite(reads.view("tip_site_linvel")).all()
    # This fixture actually grasps the cube: do not accept disconnected zeros.
    assert (reads.view("tip_contact_found") > 0).any()
    assert (reads.view("distal_contact_found") > 0).any()
    assert reads.view("tip_site_linvel").abs().max() > 0


@pytest.mark.integration
@pytest.mark.parametrize("task", ["wuji-hand2-reorient", "wuji-hand2-pen-spin", "wuji-hand2-pen-spin-single-axis"])
def test_exported_physics_readback(task: str) -> None:
    from motrix_env_core import registry
    from motrix_env_core.sim.selection.actuator import ActuatorSelector
    from motrix_env_core.sim.selection.joint import JointSelector
    from motrix_env_core.sim.selection.link import LinkSelector

    data = metadata()
    env = registry.make(task, num_envs=4, seed=42)
    env.reset()
    joints = JointSelector(entity=None, names=tuple(data["joint_names"]))
    actuators = ActuatorSelector(entity=None, names=tuple(data["actuator_names"]))
    links = LinkSelector(entity=None, names=tuple(n.replace("_joint", "_link") for n in data["joint_names"]))
    queries = dict(
        arm=joints.default_armature,
        force=actuators.default_force_range,
        mass=links.default_mass,
        kp=actuators.default_kp,
        kd=actuators.default_damping,
    )
    model = env.sim.compile_model(tuple(queries.values()))
    values = {n: q.resolve(model, context=n) for n, q in queries.items()}
    constants = data["pen_spin_constants"]
    torch.testing.assert_close(values["arm"], torch.tensor(constants["PEN_SPIN_HAND2_ARMATURE"]), atol=1e-10, rtol=1e-5)
    caps = torch.tensor(constants["PEN_SPIN_HAND2_TORQUE_LIMIT"])
    torch.testing.assert_close(values["force"], torch.stack((-caps, caps), -1))
    torch.testing.assert_close(values["mass"].sum(), torch.tensor(0.3671562), atol=1e-6, rtol=1e-5)
    if task == "wuji-hand2-reorient":
        gains = [data["reorient_constants"]["HAND2_REORIENT_ACTUATOR_GAINS"][j] for j in data["joint_names"]]
    else:
        gains = [[c["kp"], c["kv"]] for c in data["pen_spin"]["calibration"]]
    torch.testing.assert_close(torch.stack((values["kp"], values["kd"]), -1), torch.tensor(gains), atol=1e-7, rtol=1e-5)
