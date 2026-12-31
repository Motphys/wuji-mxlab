"""Give the native motion sampler a contiguous SuperMimic replay clock."""

from dataclasses import dataclass, fields

import torch
from motrix_env_core.config import configclass
from motrix_rl_supermimic.reference_command import ReferenceCommand

from ..mdp.commands import SingleHandTrackingCommand, SingleHandTrackingCommandCfg
from ..motion import axis_points


@dataclass(frozen=True)
class TimedMotion(SingleHandTrackingCommand, ReferenceCommand):
    def _publish(self, env_ids=None):
        super()._publish(env_ids)
        rows = slice(None) if env_ids is None else env_ids
        clip = self.trajectory_ids[rows]
        start = self.trajectory_starts[clip]
        offset = self.time_steps[rows].minimum(self.trajectory_ends[clip] - start - 1)
        # Negative offsets count down the first-frame hold without skipping it in imagination.
        self.frame[rows] = start + (clip + 1) * self.hold_max + offset


@configclass(kw_only=True)
class TimedMotionCfg(SingleHandTrackingCommandCfg):
    def __call__(self, ctx):
        device = torch.empty(0).device
        with torch.device("cpu"):
            source = super().__call__(ctx)
        args = {f.name: getattr(source, f.name) for f in fields(source) if f.init}
        term = TimedMotion(
            frame=torch.zeros(ctx.num_envs, dtype=torch.long),
            **{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in args.items()},
        )
        term._publish()
        return term


class Timeline:
    def __init__(self, motion):
        lengths = motion.trajectory_ends - motion.trajectory_starts + motion.hold_max
        clip = torch.arange(len(lengths)).repeat_interleave(lengths)
        self.ends = lengths.cumsum(0)[clip] - 1
        self.starts = self.ends + 1 - lengths[clip]
        index = torch.arange(len(clip)) - (clip + 1) * motion.hold_max
        index = index.maximum(motion.trajectory_starts[clip])
        self.pose = motion.reference_object_local[index]
        self.points = axis_points(self.pose)
        self.goals = torch.cat(
            (
                motion.reference_q[index],
                axis_points(self.pose, bounded_scale_m=0.15).flatten(1),
                motion.reference_links[index].flatten(1),
            ),
            1,
        )
