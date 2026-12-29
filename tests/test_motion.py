# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
import json
import math

import numpy as np
import pytest
import torch

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES, LINK_NAMES
from wuji_mxlab.tasks.pen_spin.motion import (
    FIXED_WRIST_WXYZ,
    _apply,
    _pose,
    axis_points,
    load_motion,
    object_velocity_from_pose,
)
from wuji_mxlab.tasks.pen_spin.tooling.clip_store import DATA_ROOT, discover_clips
from wuji_mxlab.tasks.pen_spin.tooling.recipe import resolve_recipe


def test_real_catalog_and_all_recipes():
    catalog = discover_clips(verify_hashes=True)
    assert len(catalog) == 40
    for recipe in sorted((DATA_ROOT / "recipe").glob("*.json")):
        ref = load_motion(recipe)
        assert ref.joint_pos.shape[1:] == (20,)
        assert ref.link_pos.shape[1:] == (21, 3)
        assert ref.joint_names == JOINT_NAMES and ref.link_names == LINK_NAMES
        assert ref.trajectory_starts[0] == 0
        assert ref.trajectory_ends[-1] == len(ref.joint_pos)
        assert torch.equal(ref.trajectory_starts[1:], ref.trajectory_ends[:-1])
        assert torch.isfinite(ref.object_pose_w).all()
        torch.testing.assert_close(
            torch.linalg.vector_norm(ref.object_pose[:, 3:], dim=-1), torch.ones(len(ref.joint_pos))
        )
        ref.require_control_dt(0.02)
        with pytest.raises(ValueError):
            ref.require_control_dt(0.01)


def test_rebase_quaternion_and_boundary_derivatives():
    recipe = DATA_ROOT / "recipe/01_single_axis.json"
    resolved = resolve_recipe(recipe)
    ref = load_motion(recipe)
    fixed = _pose(torch.tensor(FIXED_WRIST_WXYZ))
    torch.testing.assert_close(ref.wrist_pose_w, fixed.expand(len(ref.joint_pos), 7))
    with np.load(resolved.clips[0].npz_path, allow_pickle=False) as d:
        wrist = _pose(torch.tensor(d["wrist_pose_w"]))
        obj = _pose(torch.tensor(d["object_pose_w"]))
        n = len(obj)
        # Local reference recomposed with original moving wrist reproduces data.
        reconstructed = _apply(wrist[:, 3:], ref.object_pose[:n, :3]) + wrist[:, :3]
        torch.testing.assert_close(reconstructed, obj[:, :3], atol=1e-6, rtol=1e-5)
    for start, end in zip(ref.trajectory_starts, ref.trajectory_ends, strict=True):
        start, end = int(start), int(end)
        if end - start > 1:
            torch.testing.assert_close(ref.joint_vel[end - 1], ref.joint_vel[end - 2])
            torch.testing.assert_close(ref.object_linvel_w[end - 1], ref.object_linvel_w[end - 2])
    ids = torch.arange(len(ref.clip_ids))
    torch.testing.assert_close(ref.frame_ids(ids, torch.full_like(ids, 10**6)), ref.trajectory_ends - 1)
    torch.testing.assert_close(ref.frame_ids(ids, torch.full_like(ids, -100)), ref.trajectory_starts)


def test_axis_semantics_and_angular_sign():
    pose = torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0], [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0]])
    points = axis_points(pose)
    torch.testing.assert_close(points[0], points[1])  # shaft-roll is invisible
    torch.testing.assert_close(points[0, :, 0], torch.tensor([1.1, 0.9]))
    assert torch.all(axis_points(pose, bounded_scale_m=0.15).abs() <= 0.15)
    dt = 0.02
    pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, math.sin(0.1), math.cos(0.1)]])
    _, ang = object_velocity_from_pose(pose, frame_dt=dt)
    torch.testing.assert_close(ang, torch.tensor([[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]]))
    pose[1, 3:] *= -1
    _, opposite = object_velocity_from_pose(pose, frame_dt=dt)
    torch.testing.assert_close(ang, opposite)


def _catalog(tmp_path):
    root = tmp_path / "clips"
    group = root / "g"
    group.mkdir(parents=True)
    path = group / "c.npz"
    np.savez(
        path,
        reference_qpos=np.zeros((2, 20), dtype=np.float32),
        wrist_pose_w=np.tile([0, 0, 0, 1, 0, 0, 0], (2, 1)),
        object_pose_w=np.tile([0, 0, 0, 1, 0, 0, 0], (2, 1)),
        link_pos_w=np.zeros((2, 21, 3)),
    )
    import hashlib

    index = {
        "schema": "wuji_pen_spin_clips:1",
        "group_id": "g",
        "group_name": "test",
        "frame_dt": 0.02,
        "clip_count": 1,
        "clips": [{"clip_id": "c", "file": "c.npz", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}],
    }
    (group / "index.json").write_text(json.dumps(index))
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"schema": "wuji_pen_spin_recipe:1", "groups": ["g"]}))
    return root, recipe, path, index


def test_reject_hash_path_schema_and_malformed_pose(tmp_path):
    root, recipe, path, index = _catalog(tmp_path)
    assert len(load_motion(recipe, clips_root=root).clip_ids) == 1
    path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="SHA-256"):
        resolve_recipe(recipe, clips_root=root)
    recipe.write_text(json.dumps({"schema": "wrong", "groups": ["g"]}))
    with pytest.raises(ValueError, match="schema"):
        resolve_recipe(recipe, clips_root=root)
    recipe.write_text(json.dumps({"schema": "wuji_pen_spin_recipe:1", "clips": ["../c"]}))
    with pytest.raises(ValueError):
        resolve_recipe(recipe, clips_root=root)


def test_reject_zero_quaternion_and_wrong_joint_width(tmp_path):
    root, recipe, path, index = _catalog(tmp_path)
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["wrist_pose_w"][:, 3:] = 0
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="quaternion"):
        load_motion(recipe, clips_root=root, verify_hashes=False)
    arrays["wrist_pose_w"][:, 3] = 1
    arrays["reference_qpos"] = np.zeros((2, 19))
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="reference_qpos"):
        load_motion(recipe, clips_root=root, verify_hashes=False)


def test_pen_scene_physics_and_clip_reset():
    import motrixsim as mx

    metadata = json.loads((DATA_ROOT.parents[1] / "src/wuji_mxlab/assets/metadata.json").read_text())
    scene = DATA_ROOT.parents[1] / "src/wuji_mxlab/assets" / metadata["pen_spin"]["scene"]
    model = mx.load_model(scene)
    assert model.joint_names == list(JOINT_NAMES)
    assert set(LINK_NAMES) <= set(model.link_names)
    import xml.etree.ElementTree as ET

    xml = ET.parse(scene)
    visual = ET.parse(scene.parents[2] / "hand2_visual/mjcf/pen_spin.xml")
    for tag in ("default", "actuator"):
        assert ET.tostring(xml.find(tag)).strip() == ET.tostring(visual.find(tag)).strip()
    for actuator, cal in zip(xml.findall("actuator/position"), metadata["pen_spin"]["calibration"], strict=True):
        # MuJoCo's canonical XML export rounds calibrated coefficients.
        assert float(actuator.get("kp")) == pytest.approx(cal["kp"], rel=1e-5)
        assert float(actuator.get("kv")) == pytest.approx(cal["kv"], rel=1e-5)
        joint = actuator.attrib["joint"]
        assert joint == cal["joint"]
        cap = metadata["reorient_constants"]["HAND2_REORIENT_ACTUATOR_FORCE_LIMITS"][joint]
        assert cap == cal["actuator_torque_limit"] == cal["joint_torque_limit"]
        joint_node = visual.find(f"worldbody//joint[@name='{joint}']")
        assert joint_node.attrib["actuatorfrcrange"] == actuator.attrib["forcerange"]
        assert list(map(float, actuator.attrib["forcerange"].split())) == [-cap, cap]
    ref = load_motion(DATA_ROOT / "recipe/01_single_axis.json")
    data = mx.SceneData(model, batch=[4])
    q = data.dof_pos.copy()
    q[:, :20] = ref.joint_pos[0].numpy()
    q[:, 20:] = ref.object_pose_w[0].numpy()
    data.reset(model, dof_pos=q, dof_vel=np.zeros_like(data.dof_vel), forward_kinematic=True)
    status = np.zeros(4, dtype=np.int32)
    for i in range(200):
        data.actuator_ctrls = np.broadcast_to(ref.joint_pos[i // 4].numpy(), (4, 20)).copy()
        mx.step(model, data, result=status)
        assert not np.any(status)
        assert np.isfinite(data.dof_pos).all()


def test_unknown_excluded_and_duplicate_ids(tmp_path):
    root, recipe, path, index = _catalog(tmp_path)
    for fields in (
        {"groups": ["missing"]},
        {"groups": ["g", "g"]},
        {"groups": ["g"], "exclude_clips": ["g/c"]},
        {"clips": ["g/c"], "exclude_clips": ["g/c"]},
    ):
        recipe.write_text(json.dumps({"schema": "wuji_pen_spin_recipe:1", **fields}))
        with pytest.raises(ValueError):
            resolve_recipe(recipe, clips_root=root)
