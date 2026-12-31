"""Expose a SuperMimic policy to Wuji's native deterministic evaluation loops."""

from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Box
from motrix_env_core import registry
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_rl_supermimic.config import AgentCfg

# (Width of the native flat observation, start and end of the goal term.)
LAYOUTS = {"wuji-hand2-pen-spin": (167, 0, 89), "wuji-hand2-reorient": (69, 43, 49)}


def read_policy_checkpoint(path):
    # MotrixLab policy snapshots include the observation specs and their Box bounds.
    with torch.serialization.safe_globals(
        [
            ObservationSpec,
            ObservationGroupSpec,
            Box,
            np.ndarray,
            np.dtype,
            np._core.multiarray._reconstruct,
            type(np.dtype(np.float32)),
            type(np.dtype(bool)),
        ]
    ):
        return torch.load(path, map_location="cpu", weights_only=True)


class SuperMimicActor(torch.nn.Module):
    """Split the same current command out of a native observation as in training."""

    memory_size = 0

    def __init__(self, task: str, agent: AgentCfg, obs_dim: int, action_dim: int, checkpoint: Path | None):
        super().__init__()
        width, self.start, self.end = LAYOUTS[task]
        if obs_dim != width or action_dim != 20 or agent.pi_ref_skip:
            raise ValueError("Expected a Wuji SuperMimic policy with the native observation and 20 residual actions")
        goal_dim = self.end - self.start
        frame_dim = width - goal_dim
        cfg = registry.make_env_config(task + "-supermimic")
        if task == "wuji-hand2-pen-spin":
            cfg = cfg.for_evaluation()
        saved = read_policy_checkpoint(checkpoint) if checkpoint is not None else None
        if saved is None:
            spec = ObservationGroupSpec(Box(-np.inf, np.inf, (frame_dim,), dtype=np.float32))
        else:
            groups = saved["observation_spec"]
            spec = groups.policy
            if (
                saved["goal_frames"] != cfg.goal_frames
                or spec.history_length != 1
                or spec.frame_space.shape != (frame_dim,)
                or groups["goal"].space.shape != (goal_dim,)
            ):
                raise ValueError("SuperMimic checkpoint layout does not match this Wuji task")
        # Share the task factory used by the learner, collector and mxlab play.
        self.actor = cfg.build_policy(agent, spec, goal_dim, action_dim, None)
        if saved is not None:
            self.actor.load_state_dict(saved["pi"])
        self.uses_ema_residual = bool(getattr(self.actor, "ema_residual_feedback", False))

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        goal = obs[:, self.start : self.end]
        frame = torch.cat((obs[:, : self.start], obs[:, self.end :]), dim=1)
        return self.actor(frame.unsqueeze(1), goal)

    def mean_step(self, obs: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mean(obs), hidden
