# SPDX-License-Identifier: Apache-2.0
"""CPU sampling contracts: completed trials, forward smoothing and diagnostics."""

import torch
from motrix_env_core.manager.commands import CommandManager
from test_pen_state import build, motion, runtime

from wuji_mxlab.tasks.pen_spin.mdp.commands import SingleHandTrackingCommandCfg
from wuji_mxlab.tasks.pen_spin.tooling.clip_store import DATA_ROOT


def test_forward_smoothing_replicates_clip_edge_without_crossing_clips():
    cmd = motion(
        trajectory_sampling_mode="adaptive", adaptive_sampling_kernel_size=3, adaptive_sampling_kernel_decay=0.5
    )
    cmd.bin_failure_scores.zero_()
    last = int(cmd.bin_counts[0] - 1)
    cmd.bin_failure_scores[last] = 1
    smoothed = cmd._smoothed_bin_failure_scores()
    torch.testing.assert_close(smoothed[last], torch.tensor(1.0))
    torch.testing.assert_close(smoothed[last - 1], torch.tensor(3 / 7))
    torch.testing.assert_close(smoothed[last - 2], torch.tensor(1 / 7))
    if last + 1 < smoothed.numel():
        assert smoothed[last + 1] == 0
    probabilities = cmd._adaptive_sampling_probabilities()
    torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0))
    assert (probabilities >= (cmd.uniform_mix / probabilities.numel()) * (1 - 1e-6)).all()


def test_tiny_positive_failure_scores_keep_unit_sum_sampling_distribution():
    cmd = motion(trajectory_sampling_mode="adaptive")
    cmd.bin_failure_scores.fill_(1e-10)
    probabilities = cmd._adaptive_sampling_probabilities()
    torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0))
    torch.testing.assert_close(probabilities, torch.full_like(probabilities, 1.0 / probabilities.numel()))


def test_explicit_and_sim_only_resets_do_not_count_as_completed_trials():
    cmd = motion(trajectory_sampling_mode="adaptive", first_frame_hold_prob=0.0)
    ctx = runtime(cmd)
    cmd.elapsed_steps.fill_(40)
    cmd.time_steps.fill_(40)
    cmd.reset(ctx, torch.arange(3), torch.ones(3, dtype=torch.bool))
    assert cmd.pending_counts.sum() == 0
    cmd.elapsed_steps.fill_(40)
    ctx.terminated.fill_(True)
    cmd.reset(ctx, torch.arange(3), torch.zeros(3, dtype=torch.bool))
    assert cmd.pending_counts.sum() == 0


def test_timeout_counts_survival_and_count_weighted_ema_waits_for_step_clock():
    cmd = motion(
        trajectory_sampling_mode="adaptive",
        first_frame_hold_prob=0.0,
        adaptive_sampling_update_steps=2,
        adaptive_sampling_ema_decay=0.5,
    )
    ctx = runtime(cmd)
    cmd.trajectory_ids.zero_()
    cmd.episode_start_steps.zero_()
    cmd.time_steps.fill_(40)
    cmd.elapsed_steps.fill_(ctx.max_episode_steps)
    ctx.truncated.fill_(True)
    ctx.terminated[0] = True
    cmd.reset(ctx, torch.arange(3), torch.ones(3, dtype=torch.bool))
    assert cmd.pending_counts[1] == 3
    assert cmd.pending_failures[1] == 1
    assert cmd.bin_failure_scores.sum() == 0
    cmd.advance(ctx)
    assert cmd.bin_failure_scores.sum() == 0
    cmd.advance(ctx)
    torch.testing.assert_close(cmd.bin_failure_scores[1], torch.tensor((1 - 0.5**3) / 3))
    assert cmd.pending_counts.sum() == 0


def test_sampling_metrics_are_registered_and_describe_selected_distribution():
    manager = CommandManager(
        {
            "motion": SingleHandTrackingCommandCfg(
                recipe_path=str(DATA_ROOT / "recipe/01_single_axis.json"),
                trajectory_sampling_mode="adaptive",
                first_frame_hold_prob=0.0,
            )
        },
        build(),
        3,
    )
    cmd = manager.terms["motion"]
    ctx = runtime(cmd)
    cmd.reset(ctx, torch.arange(3), torch.ones(3, dtype=torch.bool))
    bins = cmd.bin_failure_scores.numel()
    torch.testing.assert_close(manager.metrics["sampling_entropy"], torch.tensor(1.0))
    torch.testing.assert_close(manager.metrics["sampling_top1_prob"], torch.tensor(1 / bins))
    # A partial reset publishes one distribution, not a mix of old and new lanes.
    cmd.bin_failure_scores[2] = 1.0
    cmd.reset(ctx, torch.tensor([0]), torch.ones(1, dtype=torch.bool))
    torch.testing.assert_close(
        manager.metrics["sampling_top1_prob"], torch.tensor(1 - cmd.uniform_mix + cmd.uniform_mix / bins)
    )
    assert manager.metrics["sampling_entropy"] < 1


def test_bin_duration_rounds_to_nearest_frame_and_excludes_final_start_frame():
    cmd = motion(trajectory_sampling_mode="adaptive", adaptive_sampling_bin_seconds=0.049)
    assert cmd.bin_size == 2  # 2.45 frames: round, not ceil.
    lengths = cmd.trajectory_ends - cmd.trajectory_starts
    assert (cmd.bin_stop <= (lengths[cmd.bin_trajectory] - 1).clamp_min(1)).all()
