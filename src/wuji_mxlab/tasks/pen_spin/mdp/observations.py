# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Pen tracking observations."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.observations import ObservationRuntime, ObservationTermCfg, ObsTerm
from motrix_env_core.math.quaternion import mul
from motrix_env_core.sim.selection.link import LinkSelector

from wuji_mxlab.tasks.pen_spin.mdp.helpers import (
    _rotation_noise,
    _uniform,
    object_pose_wrist_local,
    world_points_to_wrist_local,
)
from wuji_mxlab.tasks.pen_spin.motion import axis_points


@dataclass(frozen=True)
class ObjectPoseCamera(ObservationRuntime):
    """Hold a delayed, noisy palm-local measurement of the pen axis."""

    history: torch.Tensor
    age: torch.Tensor
    length: torch.Tensor
    holding: torch.Tensor
    hold_ticks: torch.Tensor
    bias_pos: torch.Tensor
    bias_quat: torch.Tensor
    bias_position: tuple[float, float]
    bias_orientation: tuple[float, float]
    noise_position: tuple[float, float]
    noise_orientation: tuple[float, float]
    lag_min: int
    lag_max: int
    dropout_enter_prob: float
    dropout_continue_prob: float
    dropout_max_ticks: int
    radius: float
    bounded_scale_m: float

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        self.bias_pos[env_ids] = _uniform(ctx, self.bias_pos[env_ids], self.bias_position)
        self.bias_quat[env_ids] = _rotation_noise(ctx, self.bias_quat[env_ids], self.bias_orientation)
        self.age[env_ids] = 0
        self.length[env_ids] = 0
        self.holding[env_ids] = False
        self.hold_ticks[env_ids] = 0

    def compute(
        self,
        ctx: ManagerContext,
        *,
        object_pos: torch.Tensor,
        object_quat: torch.Tensor,
        palm_pos: torch.Tensor,
        palm_quat: torch.Tensor,
    ) -> torch.Tensor:
        pose = object_pose_wrist_local(
            object_pos=object_pos, object_quat=object_quat, palm_pos=palm_pos, palm_quat=palm_quat
        )
        position = pose[:, :3] + self.bias_pos + _uniform(ctx, pose[:, :3], self.noise_position)
        quat = mul(self.bias_quat, pose[:, 3:])
        quat = mul(_rotation_noise(ctx, quat, self.noise_orientation), quat)
        selected = self._advance_history(ctx, torch.cat((position, quat), -1))
        return axis_points(selected, self.radius, bounded_scale_m=self.bounded_scale_m).flatten(1)

    def _advance_history(self, ctx: ManagerContext, pose: torch.Tensor) -> torch.Tensor:
        first_frame = self.length == 0
        self.history.copy_(torch.cat((pose[:, None], self.history[:, :-1]), dim=1))
        self.length.copy_((self.length + 1).clamp_max(self.history.shape[1]))
        roll = ctx.rand.uniform_like(pose[:, 0])
        holding = torch.where(
            self.holding,
            (roll < self.dropout_continue_prob) & (self.hold_ticks < self.dropout_max_ticks),
            roll < self.dropout_enter_prob,
        )
        if self.dropout_enter_prob <= 0.0:
            holding = torch.zeros_like(holding)
        # Reset rows have no previous frame to hold; age cannot exceed the valid history.
        holding = holding & ~first_frame
        self.holding.copy_(holding)
        self.hold_ticks.copy_(torch.where(holding, self.hold_ticks + 1, 0))
        fresh = (ctx.rand.uniform_like(roll) * (self.lag_max - self.lag_min + 1)).long() + self.lag_min
        aged = self.age + 1
        age = torch.where(holding, aged, torch.minimum(fresh, aged))
        self.age.copy_(torch.minimum(age, self.length - 1).clamp_min(0))
        return self.history.gather(1, self.age[:, None, None].expand(-1, 1, 7)).squeeze(1)


@configclass(kw_only=True)
class ObjectPoseCameraCfg(ObservationTermCfg):
    bias_position_m: tuple[float, float] = (-0.008, 0.008)
    bias_orientation_rad: tuple[float, float] = (-0.05, 0.05)
    noise_position_m: tuple[float, float] = (-0.002, 0.002)
    noise_orientation_rad: tuple[float, float] = (-0.015, 0.015)
    lag_ticks: tuple[int, int] = (1, 1)
    dropout_enter_prob: float = 0.03
    dropout_continue_prob: float = 0.78
    dropout_max_ticks: int = 40
    radius: float = 0.1
    bounded_scale_m: float = 0.15

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        for bounds in (
            self.bias_position_m,
            self.bias_orientation_rad,
            self.noise_position_m,
            self.noise_orientation_rad,
        ):
            if not all((math.isfinite(x) for x in bounds)) or bounds[0] > bounds[1]:
                raise ValueError("camera ranges must be finite and ordered")
        if self.lag_ticks[0] < 0 or self.lag_ticks[1] < self.lag_ticks[0] or self.dropout_max_ticks < 0:
            raise ValueError("invalid camera lag/dropout range")
        if not 0 <= self.dropout_enter_prob <= 1 or not 0 <= self.dropout_continue_prob <= 1:
            raise ValueError("camera dropout probabilities must be in [0,1]")
        if (
            not math.isfinite(self.radius)
            or self.radius <= 0
            or (not math.isfinite(self.bounded_scale_m))
            or (self.bounded_scale_m <= 0)
        ):
            raise ValueError("camera radius/scale must be finite and positive")
        n, width = (ctx.num_envs, self.lag_ticks[1] + self.dropout_max_ticks + 1)
        history = torch.zeros(n, width, 7)
        history[..., 6] = 1
        quat = torch.zeros(n, 4)
        quat[:, 3] = 1
        runtime = ObjectPoseCamera(
            history=history,
            age=torch.zeros(n, dtype=torch.long),
            length=torch.zeros(n, dtype=torch.long),
            holding=torch.zeros(n, dtype=torch.bool),
            hold_ticks=torch.zeros(n, dtype=torch.long),
            bias_pos=torch.zeros(n, 3),
            bias_quat=quat,
            bias_position=self.bias_position_m,
            bias_orientation=self.bias_orientation_rad,
            noise_position=self.noise_position_m,
            noise_orientation=self.noise_orientation_rad,
            lag_min=self.lag_ticks[0],
            lag_max=self.lag_ticks[1],
            dropout_enter_prob=self.dropout_enter_prob,
            dropout_continue_prob=self.dropout_continue_prob,
            dropout_max_ticks=self.dropout_max_ticks,
            radius=self.radius,
            bounded_scale_m=self.bounded_scale_m,
        )
        palm = LinkSelector(entity=None, names="right_palm_link")
        pen = LinkSelector(entity=None, names="cube")
        return ObsTerm(
            runtime,
            kwargs={
                "palm_pos": palm.position,
                "palm_quat": palm.quaternion,
                "object_pos": pen.position,
                "object_quat": pen.quaternion,
            },
        )


def biased_joint_position(ctx: ManagerContext, *, joint_pos: torch.Tensor, defaults: torch.Tensor) -> torch.Tensor:
    return joint_pos - defaults + ctx.shared["encoder_bias"]


def object_axis_points_wrist_local_bounded(
    ctx: ManagerContext,
    *,
    radius: float,
    bounded_scale_m: float,
    object_pos: torch.Tensor,
    object_quat: torch.Tensor,
    palm_pos: torch.Tensor,
    palm_quat: torch.Tensor,
) -> torch.Tensor:
    pose = object_pose_wrist_local(
        object_pos=object_pos, object_quat=object_quat, palm_pos=palm_pos, palm_quat=palm_quat
    )
    return axis_points(pose, radius, bounded_scale_m=bounded_scale_m).flatten(1)


def link_pos_wrist_local(
    ctx: ManagerContext, *, link_pos: torch.Tensor, palm_pos: torch.Tensor, palm_quat: torch.Tensor
) -> torch.Tensor:
    return world_points_to_wrist_local(link_pos=link_pos, palm_pos=palm_pos, palm_quat=palm_quat).flatten(1)


def joint_position_error(ctx: ManagerContext, *, joint_pos: torch.Tensor) -> torch.Tensor:
    return joint_pos - ctx.commands["motion"].joint_pos


def link_position_error(
    ctx: ManagerContext, *, link_pos: torch.Tensor, palm_pos: torch.Tensor, palm_quat: torch.Tensor
) -> torch.Tensor:
    links = world_points_to_wrist_local(link_pos=link_pos, palm_pos=palm_pos, palm_quat=palm_quat)
    return (links - ctx.commands["motion"].link_pos).flatten(1)
