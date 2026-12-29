# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from scripts.evaluation.cube_motion_quality import DT, high_frequency_ratio, phase_metrics, rotation_distance


def test_rotation_sign_and_endpoint_exclusion() -> None:
    theta = np.arange(6) * 0.1
    q = np.column_stack([np.zeros((6, 2)), np.sin(theta / 2), np.cos(theta / 2)])
    q[3] *= -1
    np.testing.assert_allclose(rotation_distance(q[:-1], q[1:]), 0.1)
    z = {k: np.zeros((6, 20)) for k in ["joint_v", "target", "action", "torque"]}
    z.update(
        q=q,
        limits=np.ones((6, 20)),
        omega=np.zeros((6, 3)),
        vel=np.zeros((6, 3)),
        contact=np.zeros((6, 5)),
        detach=np.zeros(6),
        collision=np.zeros(6),
    )
    z["joint_v"][2:5] = 2
    z["torque"][2:5, :2] = [-1, 0.9]
    z["contact"][2:5, :3] = 1
    z["joint_v"][5] = 999
    m = phase_metrics(z, 2, 5, q[5])
    assert m["efficiency"] == pytest.approx(1)
    assert m["saturation"] == pytest.approx(0.05)
    assert m["abs_work_j"] == pytest.approx(3 * DT * 3.8)
    assert m["tips"] == 3
    assert "velocity_hf_ratio" not in m


def test_hf_fraction_distinguishes_sine_frequencies() -> None:
    t = np.arange(100)[:, None] * DT
    assert high_frequency_ratio(np.sin(2 * np.pi * 15 * t)) > 0.99
    assert high_frequency_ratio(np.sin(2 * np.pi * 3 * t)) < 0.01
