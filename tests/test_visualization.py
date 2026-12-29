# SPDX-License-Identifier: Apache-2.0
import hashlib
import xml.etree.ElementTree as ET

import motrixsim as mx
import numpy as np
import pytest

from scripts.assets.build_visual_scenes import FACES, build_scene
from wuji_mxlab.assets.robots.wuji_hand2.visual import apply_hand_visual
from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import ASSET_DIR, expanded_hand_scene
from wuji_mxlab.visualization import STUDIO, playback_scene


def test_hand_skin_preserves_articulation_and_collision(tmp_path):
    """A visual replacement must not change contact or articulated dynamics."""
    for filename in ("hand2/mjcf/reorient.xml", "hand2/mjcf/pen_spin.xml"):
        source = ASSET_DIR / filename
        original = expanded_hand_scene(source).getroot()
        derived = expanded_hand_scene(source).getroot()
        derived.find("compiler").set(
            "meshdir", str((source.parent / derived.find("compiler").get("meshdir", "")).resolve())
        )
        apply_hand_visual(derived)
        for selector in (".//body", ".//joint", ".//inertial", "actuator/position", "contact/exclude"):
            assert [e.attrib for e in original.findall(selector)] == [e.attrib for e in derived.findall(selector)]
        palm = original.find(".//body[@name='right_palm_link']")
        for geom in palm.iter("geom"):
            if geom.get("group") == "1":
                continue
            actual = dict(derived.find(f".//geom[@name='{geom.get('name')}']").attrib)
            actual.pop("group", None)
            expected = dict(geom.attrib)
            expected.pop("group", None)
            assert actual == expected
        skin = [g for g in derived.iter("geom") if g.get("name", "").startswith("apple_visual_")]
        assert len(skin) == 31
        for geom in skin:
            assert geom.get("contype") == geom.get("conaffinity") == "0"
            assert geom.get("mass") == geom.get("density") == "0"
            assert geom.get("material") == "WujiHand2"
        # Compile the skin-only overlay to catch asset-path/texture/mesh issues.
        path = tmp_path / source.name
        ET.ElementTree(derived).write(path)
        a, b = mx.load_model(source), mx.load_model(path)
        assert a.joint_names == b.joint_names
        np.testing.assert_array_equal(a.joint_limits, b.joint_limits)
        da, db = mx.SceneData(a), mx.SceneData(b)
        # Same initial state and controls must produce the same motion even
        # with contacts: rendering geoms must never enter the contact solver.
        controls = np.full(a.num_actuators, 0.25, dtype=np.float32)
        da.actuator_ctrls = controls
        db.actuator_ctrls = controls
        for _ in range(30):
            a.step(da)
            b.step(db)
        np.testing.assert_allclose(da.dof_pos, db.dof_pos, rtol=0, atol=1e-6)
        np.testing.assert_allclose(da.dof_vel, db.dof_vel, rtol=0, atol=1e-6)


def test_cube_studio_preserves_physics_and_source():
    source = ASSET_DIR / "hand2/mjcf/reorient.xml"
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    path = STUDIO / source.name
    assert path.read_bytes() == build_scene(source, enhanced=True)
    original = expanded_hand_scene(source)
    derived = expanded_hand_scene(path)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    for selector in (".//joint", ".//inertial", "actuator/position", "contact/exclude"):
        assert [e.attrib for e in original.findall(selector)] == [e.attrib for e in derived.findall(selector)]
    physical = derived.find(".//body[@name='cube']/geom[@name='cube']")
    assert physical.attrib == original.find(".//body[@name='cube']/geom[@name='cube']").attrib
    ghost = derived.find(".//body[@name='reference_cube']")
    assert ghost.get("mocap") == "true"
    assert len(ghost.findall("geom")) == 6
    for geom in ghost.findall("geom"):
        assert geom.get("contype") == geom.get("conaffinity") == "0"
        assert geom.get("density") == "0"
    assert derived.find("visual/ssgi").get("active") == "true"
    assert derived.find("visual/tonemapping").get("method") == "aces"
    assert derived.find("visual/map").get("envmapintensity") == "500"
    hdr = derived.find("asset/texture[@type='envhdr']")
    assert hdr.get("colorspace") == "linear"
    assert derived.find("worldbody/light[@name='studio_sun']").get("type") == "directional"
    a, b = mx.load_model(source), mx.load_model(path)
    assert a.joint_names == b.joint_names and a.actuator_names == b.actuator_names
    np.testing.assert_array_equal(a.joint_limits, b.joint_limits)
    assert a.num_dof_pos == b.num_dof_pos


def test_pen_studio_preserves_physics_and_source():
    source = ASSET_DIR / "hand2/mjcf/pen_spin.xml"
    before = source.read_bytes()
    path = STUDIO / source.name
    assert path.read_bytes() == build_scene(source, enhanced=True)
    original, derived = expanded_hand_scene(source), expanded_hand_scene(path)
    assert source.read_bytes() == before
    for selector in (".//joint", ".//inertial", "actuator/position", "contact/exclude"):
        assert [e.attrib for e in original.findall(selector)] == [e.attrib for e in derived.findall(selector)]
    for geom in original.findall(".//geom"):
        if geom.get("group") == "1" and geom.get("contype", "1") == geom.get("conaffinity", "1") == "0":
            continue  # Render-only source geoms are intentionally replaced.
        if geom.get("name"):
            actual = dict(derived.find(f".//geom[@name='{geom.get('name')}']").attrib)
            expected = dict(geom.attrib)
            # Collision groups are render visibility only; all physical fields
            # remain unchanged when the old collision overlay is hidden.
            actual.pop("group", None)
            expected.pop("group", None)
            assert actual == expected
    ground = derived.find("worldbody/geom[@name='studio_ground']")
    assert ground.get("contype") == ground.get("conaffinity") == "0"
    assert ground.get("density") == "0"
    a, b = mx.load_model(source), mx.load_model(path)
    assert a.joint_names == b.joint_names and a.actuator_names == b.actuator_names
    np.testing.assert_array_equal(a.joint_limits, b.joint_limits)
    assert a.num_dof_pos == b.num_dof_pos


@pytest.mark.parametrize("mode", ["original", "enhanced"])
def test_reference_marker_live_pose_matches_goal(monkeypatch, mode):
    import torch
    from motrix_env_core import registry
    from motrix_env_core.sim.selection.link import LinkSelector

    monkeypatch.setenv("WUJI_VISUAL", mode)
    env = registry.make("wuji-hand2-reorient", mode="play", num_envs=2, seed=101)
    env.reset()
    command = env.command_terms["reorient"]
    marker = LinkSelector(entity=None, names="reference_cube")
    query = env.sim.compile_reads({"position": marker.position, "rotation": marker.quaternion})
    query.execute()
    fixed = query.view("position").clone()
    assert (fixed[:, 2] > 0.6).all()

    def check_marker(goal):
        query.execute()
        torch.testing.assert_close(query.view("position"), fixed)
        # Quaternion signs may differ for the same rotation.
        torch.testing.assert_close((query.view("rotation") * goal).sum(-1).abs(), torch.ones(2))

    check_marker(command.goal_quat_w)
    command.in_success_window.fill_(True)
    command.window_timer.fill_(command.goal_switch_delay)
    command.goal_timer.fill_(command.min_goal_steps)
    previous = command.goal_quat_w.clone()
    env.step(torch.zeros(2, 20))
    assert command.goal_switched.all()
    check_marker(previous)
    env.reset(torch.tensor([1]))
    previous[1] = command.goal_quat_w[1]
    check_marker(previous)
    next_goal = command.goal_quat_w.clone()
    env.step(torch.zeros(2, 20))
    check_marker(next_goal)


@pytest.mark.parametrize("enhanced", [False, True])
def test_pen_reference_overlay_tracks_evaluated_frame_and_reset(enhanced):
    import torch
    from motrix_env_core.manager.env import ManagerEnv
    from motrix_env_core.sim.read import LinkPositionQuery, LinkQuaternionQuery
    from motrix_env_core.sim.selection.link import LinkSelector

    from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import make_pen_cfg

    cfg = make_pen_cfg().for_evaluation()
    original = cfg.scene
    cfg.scene = playback_scene(original, enhanced=enhanced, num_envs=2, spacing=cfg.render_spacing)
    assert cfg.scene.sensors is original.sensors and cfg.scene.file != original.file
    cfg.commands["motion"].first_frame_hold_prob = 0.0
    cfg.terminations.pop("position")
    cfg.terminations.pop("shaft")
    env = ManagerEnv(cfg, num_envs=2, seed=101, headless=True)
    env.reset()
    query = env.sim.compile_reads(
        {
            "position": LinkPositionQuery(selection=LinkSelector(entity=None, names="reference_pen")),
            "rotation": LinkQuaternionQuery(selection=LinkSelector(entity=None, names="reference_pen")),
        }
    )
    motion = env.command_terms["motion"]
    query.execute()
    torch.testing.assert_close(query.view("position"), motion.object_pose_w[:, :3])
    expected = motion.object_pose_w.clone()
    env.step(torch.zeros(2, 20))
    assert not torch.equal(motion.object_pose_w, expected)
    query.execute()
    torch.testing.assert_close(query.view("position"), expected[:, :3])
    torch.testing.assert_close((query.view("rotation") * expected[:, 3:]).sum(-1).abs(), torch.ones(2))
    # Only the selected row should switch from the evaluated frame to a new start pose.
    env.reset(torch.tensor([1]))
    expected[1] = motion.object_pose_w[1]
    query.execute()
    torch.testing.assert_close(query.view("position"), expected[:, :3])
    # At an actual reset boundary the newly displayed initial pose takes priority.
    motion.time_steps[:] = motion.trajectory_lengths - 1
    motion._publish()
    env.step(torch.zeros(2, 20))
    assert env.state.truncated.all()
    query.execute()
    torch.testing.assert_close(query.view("position"), motion.object_pose_w[:, :3])
    root = ET.parse(cfg.scene.file)
    material = root.find("asset/material[@name='reference_pen_material']")
    assert material.get("alpha_mode") == "blend"
    for geom in root.findall("worldbody/body[@name='reference_pen']/geom"):
        assert geom.get("contype") == geom.get("conaffinity") == "0"
        assert geom.get("density") == "0"


def test_physical_face_axes_and_outward_uv_basis():
    assert {n: filename for n, filename, _, _ in FACES} == {
        (1, 0, 0): "RIGHT_purple",
        (-1, 0, 0): "LEFT_blue",
        (0, 1, 0): "TOP_red",
        (0, -1, 0): "BOTTOM_cyan",
        (0, 0, 1): "FRONT_green",
        (0, 0, -1): "BACK_black",
    }
    for normal, _, u, v in FACES:
        np.testing.assert_array_equal(np.cross(u, v), normal)
