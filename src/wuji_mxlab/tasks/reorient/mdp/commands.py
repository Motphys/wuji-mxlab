# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Reorientation target FSM."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.commands import CommandCfg, CommandTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.math.quaternion import mul
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.site import SiteSelector

from wuji_mxlab.tasks.reorient.math import quat_error_magnitude, random_quat_from_uniform


@dataclass(frozen=True)
class InHandReorientCommand(CommandTerm):
    hold_counter: torch.Tensor
    goal_timer: torch.Tensor
    goal_reach_count: torch.Tensor
    in_success_window: torch.Tensor
    window_timer: torch.Tensor
    reward_hold_counter: torch.Tensor
    reward_window_timer: torch.Tensor
    reward_hold_counter_snapshot: torch.Tensor
    success_achieved: torch.Tensor
    goal_switched: torch.Tensor
    within_threshold: torch.Tensor
    ori_error: torch.Tensor
    success_threshold: float
    success_hold_steps: int
    goal_switch_delay: int
    min_goal_steps: int
    reset_tag_quat: torch.Tensor
    use_reset_tag_quat: bool
    success_interval_sum: torch.Tensor

    @property
    def goal_quat_w(self) -> torch.Tensor:
        """World target in xyzw (source property name retained)."""
        return self.command

    @property
    def goal_quat(self) -> torch.Tensor:
        return self.command

    def update(self, ctx: ManagerContext) -> None:
        self.goal_timer.add_(1)
        self.ori_error.copy_(quat_error_magnitude(self.sim["object_quat"], self.command))
        self.within_threshold.copy_(self.ori_error < self.success_threshold)
        approaching = ~self.in_success_window
        hold = torch.where(
            approaching & self.within_threshold,
            self.hold_counter + 1,
            torch.where(approaching, torch.zeros_like(self.hold_counter), self.hold_counter),
        )
        succeeded = approaching & (hold >= self.success_hold_steps)
        self.success_achieved.copy_(succeeded)
        self.goal_reach_count.add_(succeeded.to(self.goal_reach_count.dtype))
        # Count time to first success, excluding the subsequent switch delay.
        self.success_interval_sum.add_(self.goal_timer.float() * succeeded.float())
        window = self.in_success_window | succeeded
        timer = torch.where(succeeded, torch.zeros_like(self.window_timer), self.window_timer)
        timer = torch.where(window, timer + 1, timer)
        hold = torch.where(succeeded, torch.zeros_like(hold), hold)
        reward_hold = torch.where(
            window & self.within_threshold, self.reward_hold_counter + 1, self.reward_hold_counter
        )
        reward_hold = torch.where(succeeded, torch.zeros_like(reward_hold), reward_hold)
        switch = window & (timer >= self.goal_switch_delay) & (self.goal_timer >= self.min_goal_steps)
        self.goal_switched.copy_(switch)
        self.reward_window_timer.copy_(timer)
        self.reward_hold_counter_snapshot.copy_(reward_hold)
        # Source clears ordinary counters on a switch, but preserves reward snapshots.
        self.in_success_window.copy_(window & ~switch)
        self.window_timer.copy_(torch.where(switch, 0, timer))
        self.hold_counter.copy_(torch.where(switch, 0, hold))
        self.goal_timer.copy_(torch.where(switch, 0, self.goal_timer))
        self.reward_hold_counter.copy_(torch.where(switch, 0, reward_hold))

    def advance(self, ctx: ManagerContext) -> None:
        # Full-batch draws and masks keep shapes static in compiled evaluation.
        relative = random_quat_from_uniform(ctx.rand.uniform_like(self.command[:, :3]))
        goal = mul(self.sim["tag_quat"][:, 0], relative)
        self.command.copy_(torch.where(self.goal_switched[:, None], goal, self.command))

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        # Initial simulator reads are refreshed by ManagerEnv before this hook.
        # An explicit fixed quaternion supports tasks which rewrite the tag pose
        # later in this same reset pass (command hooks precede simulator writes).
        tag = (
            self.reset_tag_quat.expand(env_ids.shape[0], -1)
            if self.use_reset_tag_quat
            else self.sim["tag_quat"][env_ids, 0]
        )
        relative = random_quat_from_uniform(ctx.rand.uniform_like(self.command[env_ids, :3]))
        self.command[env_ids] = mul(tag, relative)
        self.hold_counter[env_ids] = 0
        self.goal_timer[env_ids] = 0
        self.goal_reach_count[env_ids] = 0
        self.success_interval_sum[env_ids] = 0
        self.in_success_window[env_ids] = False
        self.window_timer[env_ids] = 0
        self.reward_hold_counter[env_ids] = 0
        self.reward_window_timer[env_ids] = 0
        self.reward_hold_counter_snapshot[env_ids] = 0
        self.success_achieved[env_ids] = False
        self.goal_switched[env_ids] = False
        self.within_threshold[env_ids] = False
        self.ori_error[env_ids] = 0.0


@configclass(kw_only=True)
class InHandReorientCommandCfg(CommandCfg):
    """50 Hz defaults; queries ``object_quat``/``tag_quat`` are world xyzw."""

    success_threshold: float = 0.2
    success_hold_steps: int = 13
    goal_switch_delay: int = 50
    min_goal_interval: float = 0.0
    reset_tag_quat_xyzw: tuple[float, float, float, float] | None = None

    @property
    def simbinding(self) -> dict[str, SimDataQuery]:
        return {
            "object_quat": LinkSelector(entity=None, names="cube").quaternion,
            "tag_quat": SiteSelector(entity=None, names=("right_wrist_tag",)).quaternion,
        }

    def __call__(self, ctx: BuildContext) -> InHandReorientCommand:
        if self.success_threshold <= 0.0 or self.success_hold_steps < 1 or self.goal_switch_delay < 1:
            raise ValueError("threshold, hold steps and switch delay must be positive")
        if ctx.cfg.ctrl_dt <= 0.0 or self.min_goal_interval < 0.0:
            raise ValueError("ctrl_dt must be positive and min_goal_interval nonnegative")
        command = torch.zeros(ctx.num_envs, 4)
        command[:, 3] = 1.0
        fixed = torch.tensor(self.reset_tag_quat_xyzw or (0.0, 0.0, 0.0, 1.0), dtype=torch.float32)
        if not bool(torch.isfinite(fixed).all()) or not bool(
            torch.isclose(fixed.norm(), fixed.new_tensor(1.0), atol=1e-5)
        ):
            raise ValueError("reset_tag_quat_xyzw must be a unit quaternion")

        def count() -> torch.Tensor:
            return torch.zeros(ctx.num_envs, dtype=torch.int32)

        def flag() -> torch.Tensor:
            return torch.zeros(ctx.num_envs, dtype=torch.bool)

        return InHandReorientCommand(
            command=command,
            hold_counter=count(),
            goal_timer=count(),
            goal_reach_count=count(),
            in_success_window=flag(),
            window_timer=count(),
            reward_hold_counter=count(),
            reward_window_timer=count(),
            reward_hold_counter_snapshot=count(),
            success_achieved=flag(),
            goal_switched=flag(),
            within_threshold=flag(),
            ori_error=torch.zeros(ctx.num_envs),
            success_threshold=self.success_threshold,
            success_hold_steps=self.success_hold_steps,
            goal_switch_delay=self.goal_switch_delay,
            min_goal_steps=max(int(self.min_goal_interval / ctx.cfg.ctrl_dt), 0),
            reset_tag_quat=fixed,
            use_reset_tag_quat=self.reset_tag_quat_xyzw is not None,
            success_interval_sum=torch.zeros(ctx.num_envs),
        )
