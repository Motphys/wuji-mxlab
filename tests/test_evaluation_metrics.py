"""Evaluation accounting independent of simulator-owned mutable buffers."""

import sys
from pathlib import Path

import pytest
import torch
import yaml
from motrix_rl_appo.config import NetworkCfg
from motrix_rl_appo.networks import build_actor

from wuji_mxlab.utils.play_runner import load_actor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/evaluation"))
from evaluate_pen_spin import PenStatistics  # noqa: E402
from evaluate_reorient import CubeStatistics  # noqa: E402


def test_cube_terminal_error_and_success_survive_reset_buffer_mutation():
    stats = CubeStatistics(2)
    error = torch.tensor([2.0, 0.1])
    success = torch.tensor([False, True])
    done = torch.tensor([True, False])
    stats.record(error, success, done, torch.tensor([1.0, 3.0]))
    error.zero_()
    success.zero_()
    done.zero_()
    result = stats.result()
    assert result["goals_total"] == 1
    assert result["terminations_total"] == 1
    assert result["mean_terminal_orientation_error_rad"] == 2
    assert result["mean_orientation_error_rad"] == pytest.approx(1.05)
    assert result["lanes_with_success_fraction"] == 0.5
    assert result["lanes_with_termination_fraction"] == 0.5
    assert result["goals_per_lane"] == [0, 1]


def test_full_clip_completion_requires_no_failure_and_excludes_timeouts():
    stats = PenStatistics(4)
    stats.record(
        torch.tensor([0.1, 0.2, 0.3, 0.4]),
        torch.zeros(4),
        torch.tensor([True, True, False, False]),
        torch.tensor([False, True, False, False]),
        torch.tensor([True, True, True, False]),
        torch.zeros(4),
        joint_rms=torch.tensor([0.0, 0.1, 0.2, 0.3]),
        link_mean=torch.full((4,), 0.02),
    )
    result = stats.result()
    assert result["mean_joint_rms_rad"] == pytest.approx(0.15)
    assert result["mean_link_error_m"] == pytest.approx(0.02)
    assert result["full_clips_completed"] == 1
    assert result["failed_episodes"] == 1
    assert result["budget_timeout_episodes"] == 1
    assert result["whole_clip_completion_rate"] == pytest.approx(1 / 3)


def test_actor_uses_saved_network_declaration(tmp_path):
    cfg = {
        "task": {"env": "wuji-hand2-reorient", "algo": "appo"},
        "algo": {
            "actor": {
                "hidden_dims": [7, 5],
                "activation": "tanh",
                "normalize_observations": False,
                "init_noise_std": 0.3,
            }
        },
    }
    config_path = tmp_path / "task_config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    expected = build_actor(NetworkCfg(**cfg["algo"]["actor"]), 9, 2)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"learner": {"actor": expected.state_dict()}}, checkpoint)
    actor = load_actor(checkpoint, None, 9, 2, "checkpoint", "wuji-hand2-reorient")
    torch.testing.assert_close(actor.mean(torch.zeros(3, 9)), expected.mean(torch.zeros(3, 9)))
    with pytest.raises(ValueError, match="does not match"):
        load_actor(checkpoint, None, 9, 2, "checkpoint", "wuji-hand2-pen-spin")


@pytest.mark.integration
@pytest.mark.parametrize("task", ["cube", "pen", "pen-single-axis"])
def test_short_zero_evaluation_real_backend(task):
    if task == "cube":
        from evaluate_reorient import evaluate
    else:
        from evaluate_pen_spin import evaluate
    options = {"single_axis": True} if task == "pen-single-axis" else {}
    result = evaluate(None, num_envs=2, steps=3, seed=101, mode="zero", **options)
    assert result["transition_samples"] == 6
    assert result["mode"] == "zero"
    if task != "cube":
        expected = (
            ("wuji-hand2-pen-spin", "03_continuous_multi_axis.json")
            if task == "pen"
            else ("wuji-hand2-pen-spin-single-axis", "01_single_axis.json")
        )
        assert (result["task"], Path(result["recipe_path"]).name) == expected
        assert result["start_mode"] == "uniform_clip_first_frame_no_hold"
    else:
        terms = result["reward_terms_return_per_env"]
        assert "torque" in terms
        assert sum(terms.values()) == pytest.approx(result["mean_return_per_env"], abs=1e-5)
