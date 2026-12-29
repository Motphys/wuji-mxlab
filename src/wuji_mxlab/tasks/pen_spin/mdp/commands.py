# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Pen tracking commands."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.commands import CommandCfg, CommandTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.metrics import metric
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.selection.link import LinkSelector

from wuji_mxlab.tasks.pen_spin.mdp.metrics import tracking_metrics
from wuji_mxlab.tasks.pen_spin.motion import axis_points, load_motion


@dataclass(frozen=True)
class SingleHandTrackingCommand(CommandTerm):
    trajectory_starts: torch.Tensor
    trajectory_ends: torch.Tensor
    reference_q: torch.Tensor
    reference_dq: torch.Tensor
    reference_object_local: torch.Tensor
    reference_object_world: torch.Tensor
    reference_linear: torch.Tensor
    reference_angular: torch.Tensor
    reference_links: torch.Tensor
    trajectory_ids: torch.Tensor
    time_steps: torch.Tensor
    episode_start_steps: torch.Tensor
    elapsed_steps: torch.Tensor
    frame_ids: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    object_pose: torch.Tensor
    object_pose_w: torch.Tensor
    object_linvel_w: torch.Tensor
    object_angvel_w: torch.Tensor
    link_pos: torch.Tensor
    object_axis_points: torch.Tensor
    bounded_object_axis_points: torch.Tensor
    holding_first_frame: torch.Tensor
    reference_end: torch.Tensor
    bin_trajectory: torch.Tensor
    bin_start: torch.Tensor
    bin_stop: torch.Tensor
    bin_offsets: torch.Tensor
    bin_counts: torch.Tensor
    bin_kernel_indices: torch.Tensor
    sampling_kernel: torch.Tensor
    bin_failure_scores: torch.Tensor
    pending_counts: torch.Tensor
    pending_failures: torch.Tensor
    update_counter: torch.Tensor
    adaptive: bool
    bin_size: int
    uniform_mix: float
    ema_decay: float
    update_steps: int
    hold_probability: float
    hold_min: int
    hold_max: int
    sampling_entropy: torch.Tensor = metric(scalar=True)
    sampling_top1_prob: torch.Tensor = metric(scalar=True)
    step_position_m: torch.Tensor = metric(name="pen/step_position_m", scalar=True)
    step_shaft_rad: torch.Tensor = metric(name="pen/step_shaft_rad", scalar=True)
    step_tracking_invalid_fraction: torch.Tensor = metric(name="pen/step_tracking_invalid_fraction", scalar=True)

    @property
    def trajectory_lengths(self) -> torch.Tensor:
        return self.trajectory_ends[self.trajectory_ids] - self.trajectory_starts[self.trajectory_ids]

    def _publish(self, env_ids: torch.Tensor | None = None) -> None:
        # Preserve tensor identities: the residual action borrows joint_pos.
        rows = slice(None) if env_ids is None else env_ids
        trajectory = self.trajectory_ids[rows]
        lengths = self.trajectory_ends[trajectory] - self.trajectory_starts[trajectory]
        steps = self.time_steps[rows]
        ids = self.trajectory_starts[trajectory] + steps.clamp_min(0).minimum(lengths - 1)
        holding = steps < 0
        moving = (~holding)[:, None]
        joint_pos = self.reference_q[ids]
        object_pose = self.reference_object_local[ids]
        links = self.reference_links[ids]
        bounded_points = axis_points(object_pose, bounded_scale_m=0.15)
        self.frame_ids[rows] = ids
        self.holding_first_frame[rows] = holding
        self.joint_pos[rows] = joint_pos
        self.joint_vel[rows] = self.reference_dq[ids] * moving
        self.object_pose[rows] = object_pose
        self.object_pose_w[rows] = self.reference_object_world[ids]
        self.object_linvel_w[rows] = self.reference_linear[ids] * moving
        self.object_angvel_w[rows] = self.reference_angular[ids] * moving
        self.link_pos[rows] = links
        self.object_axis_points[rows] = axis_points(object_pose)
        self.bounded_object_axis_points[rows] = bounded_points
        self.command[rows] = torch.cat((joint_pos, bounded_points.flatten(1), links.flatten(1)), -1)

    def update(self, ctx: ManagerContext) -> None:
        # Never advance before termination/reward evaluation. This is the exact
        # reference used by the just-applied action, including final-frame action.
        # Initialization/reset and the previous advance already published this frame.
        self.reference_end.copy_(self.time_steps >= self.trajectory_lengths - 1)
        tracking_metrics(ctx, **self.sim)

    def advance(self, ctx: ManagerContext) -> None:
        self.time_steps.add_(1)
        self.elapsed_steps.add_(1)
        self.update_counter.add_(1)
        if self.adaptive:
            due = self.update_counter >= self.update_steps
            count = self.pending_counts
            rates = self.pending_failures / count.clamp_min(1)
            decay = self.ema_decay**count
            updated = decay * self.bin_failure_scores + (1 - decay) * rates
            self.bin_failure_scores.copy_(torch.where(due & (count > 0), updated, self.bin_failure_scores))
            self.pending_counts.copy_(torch.where(due, 0, count))
            self.pending_failures.copy_(torch.where(due, 0, self.pending_failures))
            self.update_counter.copy_(torch.where(due, 0, self.update_counter))
        self._publish()

    def _bin_ids(self, trajectory: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        length = self.trajectory_ends[trajectory] - self.trajectory_starts[trajectory]
        local = steps.clamp_min(0).minimum((length - 2).clamp_min(0)) // self.bin_size
        return self.bin_offsets[trajectory] + local.minimum(self.bin_counts[trajectory] - 1)

    def _smoothed_bin_failure_scores(self) -> torch.Tensor:
        # Look forward within the same clip, replicating its final bin at the edge.
        return (self.bin_failure_scores[self.bin_kernel_indices] * self.sampling_kernel).sum(-1)

    def _adaptive_sampling_probabilities(self) -> torch.Tensor:
        scores = self._smoothed_bin_failure_scores()
        uniform = torch.full_like(scores, 1.0 / scores.numel())
        score_sum = scores.sum()
        proportional = torch.where(score_sum > 0, scores / score_sum.clamp_min(torch.finfo(scores.dtype).eps), uniform)
        weights = self.uniform_mix * uniform + (1 - self.uniform_mix) * proportional
        # multinomial normalizes relative weights implicitly; inverse-CDF sampling
        # requires an explicit unit sum, including epsilon-clamped tiny scores.
        return weights / weights.sum()

    def _set_sampling_distribution_metrics(self, probabilities: torch.Tensor) -> None:
        if probabilities.numel() > 1:
            entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum() / math.log(probabilities.numel())
        else:
            entropy = probabilities.new_tensor(1.0)
        self.sampling_entropy.copy_(entropy)
        self.sampling_top1_prob.copy_(probabilities.max())

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        if self.adaptive:
            trajectory = self.trajectory_ids[env_ids]
            first = self._bin_ids(trajectory, self.episode_start_steps[env_ids])
            # advance already ran: outcomes belong to the evaluated frame.
            final = self._bin_ids(trajectory, self.time_steps[env_ids] - 1)
            valid = episode_reset & (self.elapsed_steps[env_ids] > 0)
            # episode_reset includes initialization and explicit restarts. Neither
            # is evidence of a completed trial: only real terminal/timeout flags are.
            failed = ctx.terminated[env_ids]
            timed_out = ctx.truncated[env_ids]
            valid &= (failed | timed_out) & ~ctx.sim_failed[env_ids]
            num_bins = self.bin_failure_scores.numel()
            # A difference histogram counts entered intervals without a K x bins
            # temporary (and without data-dependent output shapes under compile).
            entries = torch.zeros_like(self.pending_counts)
            exits = torch.zeros_like(self.pending_counts)
            entries.scatter_add_(0, first, valid.to(entries.dtype))
            exits.scatter_add_(0, (final + 1).clamp_max(num_bins - 1), (valid & (final + 1 < num_bins)).to(exits.dtype))
            self.pending_counts.add_((entries - exits).cumsum(0))
            self.pending_failures.scatter_add_(0, final, (failed & valid).to(self.pending_failures.dtype))
            probabilities = self._adaptive_sampling_probabilities()
            u = ctx.rand.uniform_like(self.time_steps[env_ids].float())
            sampled = torch.searchsorted(probabilities.cumsum(0), u).clamp_max(probabilities.numel() - 1)
            self.trajectory_ids[env_ids] = self.bin_trajectory[sampled]
            offsets = (ctx.rand.uniform_like(u) * (self.bin_stop[sampled] - self.bin_start[sampled])).long()
            self.time_steps[env_ids] = self.bin_start[sampled] + offsets
            self._set_sampling_distribution_metrics(probabilities)
        else:
            u = ctx.rand.uniform_like(self.time_steps[env_ids].float())
            self.trajectory_ids[env_ids] = (
                (u * self.trajectory_starts.numel()).long().clamp_max(self.trajectory_starts.numel() - 1)
            )
            self.time_steps[env_ids] = 0
            self.sampling_entropy.fill_(1.0)
            self.sampling_top1_prob.fill_(1.0 / self.trajectory_starts.numel())
        held = ctx.rand.uniform_like(self.time_steps[env_ids].float()) < self.hold_probability
        duration = (
            self.hold_min
            + (ctx.rand.uniform_like(self.time_steps[env_ids].float()) * (self.hold_max - self.hold_min + 1)).long()
        )
        self.time_steps[env_ids] = torch.where(held, -duration, self.time_steps[env_ids])
        self.episode_start_steps[env_ids] = self.time_steps[env_ids].clamp_min(0)
        self.elapsed_steps[env_ids] = 0
        self.reference_end[env_ids] = False
        self._publish(env_ids)


@configclass(kw_only=True)
class SingleHandTrackingCommandCfg(CommandCfg):
    recipe_path: str = ""
    clips_root: str | None = None
    trajectory_sampling_mode: str = "uniform"
    first_frame_hold_prob: float = 0.15
    first_frame_hold_s: tuple[float, float] = (0.5, 3.0)
    adaptive_sampling_bin_seconds: float = 0.5
    adaptive_sampling_uniform_mix: float = 0.2
    adaptive_sampling_ema_decay: float = 0.99
    adaptive_sampling_update_steps: int = 40
    adaptive_sampling_kernel_size: int = 1
    adaptive_sampling_kernel_decay: float = 0.8

    @property
    def simbinding(self) -> dict[str, SimDataQuery]:
        palm = LinkSelector(entity=None, names="right_palm_link")
        pen = LinkSelector(entity=None, names="cube")
        return {
            "object_pos": pen.position,
            "object_quat": pen.quaternion,
            "palm_pos": palm.position,
            "palm_quat": palm.quaternion,
        }

    def __call__(self, ctx: BuildContext) -> SingleHandTrackingCommand:
        ref = load_motion(self.recipe_path, clips_root=self.clips_root)
        ref.require_control_dt(ctx.cfg.ctrl_dt)
        if self.trajectory_sampling_mode not in ("uniform", "adaptive"):
            raise ValueError("sampling mode must be uniform or adaptive")
        if not 0 <= self.first_frame_hold_prob <= 1 or not 0 <= self.adaptive_sampling_uniform_mix <= 1:
            raise ValueError("probabilities must be in [0,1]")
        if not 0 <= self.adaptive_sampling_ema_decay < 1 or self.adaptive_sampling_update_steps < 1:
            raise ValueError("invalid adaptive EMA/update period")
        lo, hi = self.first_frame_hold_s
        if (
            not math.isfinite(hi)
            or not 0 <= lo <= hi
            or not math.isfinite(self.adaptive_sampling_bin_seconds)
            or self.adaptive_sampling_bin_seconds <= 0
        ):
            raise ValueError("invalid hold range/bin duration")
        if (
            not isinstance(self.adaptive_sampling_kernel_size, int)
            or isinstance(self.adaptive_sampling_kernel_size, bool)
            or self.adaptive_sampling_kernel_size < 1
        ):
            raise ValueError("adaptive_sampling_kernel_size must be a positive integer")
        if not 0 <= self.adaptive_sampling_kernel_decay <= 1:
            raise ValueError("adaptive_sampling_kernel_decay must be in [0,1]")
        n = ctx.num_envs

        def zeros(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.zeros(*shape, dtype=dtype)

        def count() -> torch.Tensor:
            return zeros(n, dtype=torch.int64)

        size = max(1, round(self.adaptive_sampling_bin_seconds / ref.frame_dt))
        counts = ((ref.trajectory_lengths - 1).clamp_min(1) + size - 1) // size
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)[:-1]))
        trajectory = torch.repeat_interleave(torch.arange(len(ref.clip_ids)), counts)
        starts = (torch.arange(int(counts.sum())) - offsets[trajectory]) * size
        stops = (starts + size).minimum((ref.trajectory_lengths[trajectory] - 1).clamp_min(1))
        bins = len(starts)
        kernel_offsets = torch.arange(self.adaptive_sampling_kernel_size)
        final_bins = offsets[trajectory] + counts[trajectory] - 1
        kernel_indices = (torch.arange(bins)[:, None] + kernel_offsets[None, :]).minimum(final_bins[:, None])
        kernel = self.adaptive_sampling_kernel_decay ** kernel_offsets.float()
        kernel /= kernel.sum()
        term = SingleHandTrackingCommand(
            command=zeros(n, 89),
            trajectory_starts=ref.trajectory_starts,
            trajectory_ends=ref.trajectory_ends,
            reference_q=ref.joint_pos,
            reference_dq=ref.joint_vel,
            reference_object_local=ref.object_pose,
            reference_object_world=ref.object_pose_w,
            reference_linear=ref.object_linvel_w,
            reference_angular=ref.object_angvel_w,
            reference_links=ref.link_pos,
            trajectory_ids=count(),
            time_steps=count(),
            episode_start_steps=count(),
            elapsed_steps=count(),
            frame_ids=count(),
            joint_pos=zeros(n, 20),
            joint_vel=zeros(n, 20),
            object_pose=zeros(n, 7),
            object_pose_w=zeros(n, 7),
            object_linvel_w=zeros(n, 3),
            object_angvel_w=zeros(n, 3),
            link_pos=zeros(n, 21, 3),
            object_axis_points=zeros(n, 2, 3),
            bounded_object_axis_points=zeros(n, 2, 3),
            holding_first_frame=zeros(n, dtype=torch.bool),
            reference_end=zeros(n, dtype=torch.bool),
            bin_trajectory=trajectory,
            bin_start=starts,
            bin_stop=stops,
            bin_offsets=offsets,
            bin_counts=counts,
            bin_kernel_indices=kernel_indices,
            sampling_kernel=kernel,
            bin_failure_scores=zeros(bins),
            pending_counts=zeros(bins),
            pending_failures=zeros(bins),
            update_counter=zeros(1, dtype=torch.int64),
            adaptive=self.trajectory_sampling_mode == "adaptive",
            bin_size=size,
            uniform_mix=self.adaptive_sampling_uniform_mix,
            ema_decay=self.adaptive_sampling_ema_decay,
            update_steps=self.adaptive_sampling_update_steps,
            hold_probability=self.first_frame_hold_prob,
            hold_min=round(lo / ref.frame_dt),
            hold_max=round(hi / ref.frame_dt),
            sampling_entropy=torch.zeros(()),
            sampling_top1_prob=torch.zeros(()),
            step_position_m=torch.zeros(()),
            step_shaft_rad=torch.zeros(()),
            step_tracking_invalid_fraction=torch.zeros(()),
        )
        term._publish()
        return term
