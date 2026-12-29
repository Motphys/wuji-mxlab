"""Cheap coordinate/termination contracts; no full scene or policy rollout."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "evaluate_mjlab_cases", Path(__file__).parents[1] / "scripts/evaluation" / "evaluate_mjlab_cases.py"
)
assert _spec is not None and _spec.loader is not None
adapter = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = adapter
_spec.loader.exec_module(adapter)


def test_quaternion_order_and_world_to_local_angular_velocity() -> None:
    quat = adapter.xyzw_to_wxyz(np.array([0.0, 0.0, 2**-0.5, 2**-0.5]))
    np.testing.assert_allclose(quat, [2**-0.5, 0.0, 0.0, 2**-0.5])
    local = adapter.rotate_vector(quat, np.array([0.0, 1.0, 0.0]), inverse=True)
    np.testing.assert_allclose(local, [1.0, 0.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(adapter.rotate_vector(quat, local), [0.0, 1.0, 0.0], atol=1e-14)


def test_freejoint_world_velocity_matches_manifest_convention() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    quat = adapter.xyzw_to_wxyz(np.array([0.0, 0.0, 2**-0.5, 2**-0.5]))
    data.qpos[3:] = quat
    linvel = np.array([0.3, -0.2, 0.1])
    angvel = np.array([0.4, 0.7, -0.6])
    data.qvel[:3] = linvel
    data.qvel[3:] = adapter.rotate_vector(quat, angvel, inverse=True)
    mujoco.mj_forward(model, data)
    measured = np.empty(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, 1, measured, 0)
    np.testing.assert_allclose(measured[:3], angvel, atol=1e-14)
    np.testing.assert_allclose(measured[3:], linvel, atol=1e-14)


def test_hold_is_consecutive_and_failure_wins() -> None:
    hold = 0
    for _ in range(12):
        status, hold = adapter.classify_step(0.1, 0.5, 0.5, hold)
        assert status is None
    assert adapter.classify_step(0.2, 0.5, 0.5, hold) == (None, 0)
    assert adapter.classify_step(0.1, 0.5, 0.5, hold) == ("success", 13)
    assert adapter.classify_step(0.1, 0.34, 0.5, hold) == ("drop", 0)
    assert adapter.classify_step(0.1, 0.5, 0.5, hold, numerical_failure=True) == ("numerical_failure", 0)
    assert adapter.classify_step(0.1, 0.5, 0.5, hold, engine_failure=True) == ("engine_failure", 0)


def test_drop_uses_case_initial_world_z_and_strict_boundary() -> None:
    assert adapter.classify_step(0.5, 0.35, 0.5, 0) == (None, 0)
    assert adapter.classify_step(0.5, 1.34, 1.5, 0) == ("drop", 0)
    assert adapter.classify_step(float("nan"), 0.5, 0.5, 12) == ("numerical_failure", 0)


def test_snapshot_hash_is_key_order_independent_and_state_sensitive() -> None:
    first = {"qpos": [0.0, 1.0], "qvel": [2.0]}
    reordered = {"qvel": [2.0], "qpos": [0.0, 1.0]}
    assert adapter.snapshot_hash(first) == adapter.snapshot_hash(reordered)
    assert adapter.snapshot_hash(first) != adapter.snapshot_hash({**first, "qvel": [3.0]})
