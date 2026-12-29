"""Single-target trial accounting and freeze semantics."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/evaluation"))
from evaluate_reorient_trials import TrialStatistics  # noqa: E402


def test_first_threshold_and_hold_completion_are_distinct():
    stats = TrialStatistics(2, 0.2, 3, 0.02)
    stats.transition(
        torch.tensor([0.19, 0.9]),
        torch.tensor([True, False]),
        torch.tensor([False, False]),
        torch.zeros(2, dtype=torch.bool),
        4,
    )
    stats.transition(
        torch.tensor([0.18, 0.8]),
        torch.tensor([True, False]),
        torch.tensor([False, False]),
        torch.zeros(2, dtype=torch.bool),
        5,
    )
    stats.transition(
        torch.tensor([0.17, 0.7]),
        torch.tensor([True, False]),
        torch.tensor([True, False]),
        torch.zeros(2, dtype=torch.bool),
        6,
    )
    stats.timeout(7)
    result = stats.result()
    assert result["completed_trials"] == 1
    assert result["timeout_trials"] == 1
    assert result["first_threshold_steps"] == [4, -1]
    assert result["hold_success_steps"] == [6, -1]
    assert result["mean_first_threshold_time_s"] == pytest.approx(0.08)
    assert result["mean_hold_success_time_s"] == pytest.approx(0.12)


def test_drop_is_terminal_and_frozen_lanes_do_not_reenter():
    stats = TrialStatistics(2, 0.2, 3, 0.02)
    stats.transition(
        torch.tensor([0.5, 0.5]),
        torch.zeros(2, dtype=torch.bool),
        torch.zeros(2, dtype=torch.bool),
        torch.tensor([True, False]),
        2,
    )
    stats.transition(
        torch.tensor([0.1, 0.1]),
        torch.ones(2, dtype=torch.bool),
        torch.ones(2, dtype=torch.bool),
        torch.zeros(2, dtype=torch.bool),
        3,
    )
    stats.timeout(4)
    result = stats.result()
    assert result["drop_trials"] == 1
    assert result["completed_trials"] == 1
    assert result["drop_steps"] == [2, -1]


def test_simultaneous_failure_and_hold_counts_as_drop():
    stats = TrialStatistics(1, 0.2, 13, 0.02)
    stats.transition(torch.tensor([0.1]), torch.tensor([True]), torch.tensor([True]), torch.tensor([True]), 1)
    stats.timeout(700)
    assert stats.result()["drop_trials"] == 1
    assert stats.result()["completed_trials"] == 0
    assert stats.result()["timeout_trials"] == 0


def test_first_physics_endpoint_has_one_dt_elapsed():
    stats = TrialStatistics(1, 0.2, 1, 0.02)
    stats.transition(torch.tensor([0.1]), torch.tensor([True]), torch.tensor([True]), torch.tensor([False]), 1)
    assert stats.result()["mean_first_threshold_time_s"] == pytest.approx(0.02)
    assert stats.result()["mean_hold_success_time_s"] == pytest.approx(0.02)


@pytest.mark.integration
def test_short_zero_trial_real_backend():
    from evaluate_reorient_trials import evaluate

    result = evaluate(None, num_envs=2, timeout_s=0.04, seed=101, mode="zero")
    assert result["trials"] == 2
    assert result["control_steps"] == 2
    assert result["completed_trials"] + result["drop_trials"] + result["timeout_trials"] == 2
    assert result["statistics_timing"].startswith("old target")
    assert min(result["initial_goal_angles_rad"]) >= torch.pi / 2
    assert result["protocol_version"].startswith("motrixsim-single-target-v2")


@pytest.mark.parametrize("angle", [-0.1, torch.pi, float("nan"), float("inf")])
def test_goal_angle_rejects_impossible_or_nonfinite_boundary(angle):
    from evaluate_reorient_trials import sample_trial_goals

    with pytest.raises(ValueError):
        sample_trial_goals(torch.tensor([[0.0, 0.0, 0.0, 1.0]]), angle, torch.Generator())


def test_uniform_rejection_bounds_and_normalization():
    from evaluate_reorient_trials import sample_trial_goals

    from wuji_mxlab.tasks.reorient.math import quat_error_magnitude

    obj = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(128, 1)
    goals = sample_trial_goals(obj, torch.pi / 2, torch.Generator().manual_seed(91))
    assert torch.all(quat_error_magnitude(obj, goals) >= torch.pi / 2)
    torch.testing.assert_close(goals.norm(dim=-1), torch.ones(128))
    assert torch.isfinite(sample_trial_goals(obj, 0, torch.Generator())).all()
    with pytest.raises(RuntimeError, match="exhausted"):
        sample_trial_goals(obj, torch.pi - 1e-8, torch.Generator().manual_seed(1), max_attempts=1)


def test_failures_are_distinct_and_nonfinite_serializes_as_null():
    import json

    stats = TrialStatistics(3, 0.2, 13, 0.02)
    stats.initialize(torch.arange(3), torch.tensor([2.0, 2.5, 3.0]))
    stats.transition(
        torch.tensor([0.1, float("nan"), 0.5]),
        torch.ones(3, dtype=torch.bool),
        torch.ones(3, dtype=torch.bool),
        torch.ones(3, dtype=torch.bool),
        1,
        cage=torch.tensor([True, False, False]),
        numerical=torch.tensor([False, True, False]),
        engine=torch.tensor([False, False, True]),
    )
    stats.timeout(700)
    result = stats.result()
    assert result["failure_counts"] == {"cage": 1, "numerical": 1, "engine": 1, "other": 0}
    assert result["drop_trials"] == 1 and result["failed_trials"] == 3
    assert result["completed_trials"] == 0 and result["timeout_trials"] == 0
    assert result["final_orientation_errors_rad"][1] is None
    assert result["min_orientation_errors_rad"] == pytest.approx([0.1, 2.5, 0.5])
    json.dumps(result, allow_nan=False)


def test_budget_ceils_sub_control_durations_and_rejects_invalid():
    from evaluate_reorient_trials import control_budget

    assert control_budget(0.041, 0.02) == 3
    assert control_budget(14, 0.02) == 700
    for timeout, dt in [(0, 0.02), (float("nan"), 0.02), (1.0, 0)]:
        with pytest.raises(ValueError):
            control_budget(timeout, dt)


@pytest.mark.integration
def test_reset_goal_refreshes_policy_and_critic_without_old_goal_history():
    from evaluate_reorient_trials import TrialEnv
    from test_critic import current_policy_frame, repeated_history

    from wuji_mxlab.tasks.reorient.reorient_env_cfg import make_reorient_cfg

    cfg = make_reorient_cfg().for_play()
    env = TrialEnv(cfg, num_envs=2, seed=11, headless=True)
    state = env.reset()
    history = repeated_history(env)
    torch.testing.assert_close(state.obs.policy, current_policy_frame(env))
    torch.testing.assert_close(state.obs.value[:, : history.shape[1]], history)
    assert min(env.trials.initial_error) >= torch.pi / 2
    state = env.reset(torch.tensor([1]))
    history = repeated_history(env)
    torch.testing.assert_close(state.obs.policy[1], current_policy_frame(env)[1])
    torch.testing.assert_close(state.obs.value[1, : history.shape[1]], history[1])


@pytest.mark.integration
def test_common_cases_apply_exact_states_goals_and_no_cage_termination():
    from evaluate_reorient_trials import TrialEnv, capture_initial_state
    from test_critic import current_policy_frame

    from wuji_mxlab.evaluation_cases import EvaluationCases, load_cases
    from wuji_mxlab.tasks.reorient.reorient_env_cfg import make_reorient_cfg

    loaded = load_cases(Path(__file__).parents[1] / "evaluation/hand2-cube-common-v1.json")
    cases = EvaluationCases(
        loaded.case_ids[:2],
        loaded.joint_pos[:2],
        loaded.joint_vel[:2],
        loaded.object_pose[:2],
        loaded.object_linvel[:2],
        loaded.object_angvel[:2],
        loaded.goal_quat[:2],
        loaded.sha256,
    )
    cfg = make_reorient_cfg().for_play()
    cfg.terminations.pop("cage_drop")
    env = TrialEnv(cfg, num_envs=2, cases=cases, seed=101, headless=True)
    state = env.reset()
    torch.testing.assert_close(env.trial_reads.view("joint_pos"), cases.joint_pos)
    torch.testing.assert_close(env.trial_reads.view("joint_vel"), cases.joint_vel)
    torch.testing.assert_close(env.trial_reads.view("object_pos"), cases.object_pose[:, :3])
    from wuji_mxlab.tasks.reorient.math import quat_error_magnitude

    # MotrixSim may canonicalize quaternion sign; SO(3) rotation must match.
    assert torch.all(quat_error_magnitude(env.trial_reads.view("object_quat"), cases.object_pose[:, 3:]) < 1e-6)
    torch.testing.assert_close(env.command_terms["reorient"].command, cases.goal_quat)
    torch.testing.assert_close(state.obs.policy, current_policy_frame(env))
    assert "cage_drop" not in env.cfg.terminations
    verification = capture_initial_state(env, cases)
    assert verification["all_within_1e-5"]
    assert max(verification["manifest_max_abs_errors"].values()) < 1e-5
    assert verification["measured"]["joint_pos"] == cases.joint_pos.tolist()
    assert set(verification["measured"]) == {
        "joint_pos",
        "joint_vel",
        "object_pose",
        "object_linvel",
        "object_angvel",
        "goal_quat",
    }
    initial_snapshot = verification["measured"]["object_pose"]
    env.step(torch.zeros(2, 20))
    assert verification["measured"]["object_pose"] == initial_snapshot
    env.reset(torch.tensor([1]))
    torch.testing.assert_close(env.trial_reads.view("object_pos")[1], cases.object_pose[1, :3])
    torch.testing.assert_close(env.command_terms["reorient"].command[1], cases.goal_quat[1])


def test_common_num_envs_conflict_and_height_drop_failure_priority():
    from evaluate_reorient_trials import evaluate

    cases_path = Path(__file__).parents[1] / "evaluation/hand2-cube-common-v1.json"
    with pytest.raises(ValueError, match="conflicts"):
        evaluate(None, num_envs=2, mode="zero", cases_path=cases_path)
    stats = TrialStatistics(2, 0.2, 13, 0.02)
    stats.transition(
        torch.tensor([0.1, 0.1]),
        torch.ones(2, dtype=torch.bool),
        torch.ones(2, dtype=torch.bool),
        torch.zeros(2, dtype=torch.bool),
        1,
        cage=torch.zeros(2, dtype=torch.bool),
        height_drop=torch.ones(2, dtype=torch.bool),
        engine=torch.tensor([False, True]),
    )
    assert stats.failure_cause == ["height_drop", "engine"]
    assert stats.result()["drop_trials"] == 1
    assert stats.result()["completed_trials"] == 0
