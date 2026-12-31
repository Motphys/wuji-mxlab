"""Restore Wuji actors and manage recurrent state for evaluation and recording."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml
from motrix_rl_appo.config import NetworkCfg
from motrix_rl_appo.networks import Actor as AppoActor
from motrix_rl_appo.networks import build_actor
from motrix_rl_supermimic.config import AgentCfg

from .supermimic_policy import LAYOUTS, SuperMimicActor


def find_task_config(checkpoint: Path) -> Path:
    for parent in checkpoint.resolve().parents:
        path = parent / "task_config.yaml"
        if path.is_file():
            return path
    raise ValueError("Cannot locate checkpoint run task_config.yaml; pass --task-config")


def load_actor(
    checkpoint: Path | None,
    config_path: Path | None,
    obs_dim: int,
    action_dim: int,
    mode: str,
    task: str,
) -> AppoActor | SuperMimicActor | None:
    """Restore an actor from its saved network declaration."""
    if mode == "zero":
        return None
    if config_path is None:
        if checkpoint is None:
            raise ValueError("Untrained actor requires --task-config; checkpoint mode requires checkpoint")
        config_path = find_task_config(checkpoint)
    config = yaml.safe_load(config_path.read_text())
    training_task = config["task"]["env"]
    algorithm = config["task"]["algo"]
    if algorithm == "supermimic" and task in LAYOUTS and training_task == task + "-supermimic":
        if mode == "checkpoint" and checkpoint is None:
            raise ValueError("checkpoint mode requires a checkpoint")
        return SuperMimicActor(
            task, AgentCfg(**config["algo"]["agent"]), obs_dim, action_dim, checkpoint if mode == "checkpoint" else None
        ).eval()
    if training_task != task:
        raise ValueError(f"Run task {training_task!r} does not match {task!r}")
    if algorithm != "appo":
        raise ValueError(f"Unsupported evaluation algorithm: {algorithm!r}")
    saved = None
    if mode == "checkpoint":
        if checkpoint is None:
            raise ValueError("checkpoint mode requires a checkpoint")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor = build_actor(NetworkCfg(**config["algo"]["actor"]), obs_dim, action_dim)
    if saved is not None:
        actor.load_state_dict(saved["learner"]["actor"])
    actor.eval()
    return actor


def pen_action(actor, env, obs: torch.Tensor) -> torch.Tensor:
    """Adapt the native APPO observation to the saved pen actor without a second filter."""
    if actor is None:
        return obs.new_zeros((obs.shape[0], env.action_space.shape[0]))
    if isinstance(actor, SuperMimicActor) and actor.uses_ema_residual:
        residual = env.action_terms["joint_pos"].processed_action
        obs = torch.cat((obs[:, : -residual.shape[1]], residual), dim=-1)
    return actor.mean(obs)


class Policy:
    """Deterministic cube actor mean. Feedforward SuperMimic uses zero-width memory.

    Memory is float32 ``[N, H]``. Rows whose episode ended are zeroed before they
    consume the next observation; callers pass the previous ``state.done``.
    """

    def __init__(self, actor: AppoActor | SuperMimicActor | None, num_envs: int, action_dim: int) -> None:
        self._actor = actor
        self._action_dim = action_dim
        self._hidden = torch.zeros(num_envs, actor.memory_size if actor is not None else 0, dtype=torch.float32)

    def __call__(self, obs: torch.Tensor, done: torch.Tensor | None = None) -> torch.Tensor:
        if self._actor is None:
            return torch.zeros(obs.shape[0], self._action_dim)
        if done is not None:
            self._hidden.masked_fill_(done[:, None], 0.0)
        action, self._hidden = self._actor.mean_step(obs, self._hidden)
        return action


def load_policy(
    checkpoint: Path | None,
    config_path: Path | None,
    obs_dim: int,
    action_dim: int,
    mode: str,
    task: str,
    num_envs: int,
) -> Policy:
    """Load an actor together with the GRU memory width its task configuration declares."""
    actor = load_actor(checkpoint, config_path, obs_dim, action_dim, mode, task)
    if actor is not None and not isinstance(actor, SuperMimicActor) and not actor.is_recurrent:
        raise ValueError("APPO cube evaluation requires a GRU actor checkpoint")
    return Policy(actor, num_envs, action_dim)
