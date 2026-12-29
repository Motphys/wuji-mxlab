"""Shared case reproducibility, angle constraints and input validation."""

import json

import pytest
import torch

from wuji_mxlab.evaluation_cases import generate_cases, load_cases
from wuji_mxlab.tasks.reorient.math import quat_error_magnitude


def test_generated_cases_are_reproducible_and_sufficiently_distant(tmp_path) -> None:
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    generate_cases(a, 17, 42)
    generate_cases(b, 17, 42)
    first, second = load_cases(a), load_cases(b)
    assert first.sha256 == second.sha256
    assert first.num_cases == 17
    assert (quat_error_magnitude(first.object_pose[:, 3:], first.goal_quat) >= torch.pi / 2 - 1e-6).all()
    torch.testing.assert_close(first.joint_pos, second.joint_pos)
    assert not first.joint_vel.any()


def test_cases_reject_wrong_conventions_and_easy_targets(tmp_path) -> None:
    path = tmp_path / "cases.json"
    generate_cases(path, 2, 1)
    data = json.loads(path.read_text())
    data["quaternion"] = "wxyz"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="convention"):
        load_cases(path)
    data["quaternion"] = "xyzw"
    data["cases"][0]["goal_quat"] = data["cases"][0]["object_pose"][3:]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="90 degree"):
        load_cases(path)
