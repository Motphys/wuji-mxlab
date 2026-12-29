"""Reproducible headless cube evaluation; statistics captured before auto-reset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from motrix_env_core.manager.env import ManagerEnv

from wuji_mxlab.tasks.reorient.reorient_env_cfg import make_reorient_cfg
from wuji_mxlab.utils.play_runner import load_policy


class CubeStatistics:
    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.samples = 0
        self.error_sum = 0.0
        self.return_sum = 0.0
        self.successes = 0
        self.terminations = 0
        self.terminal_error_sum = 0.0
        self.lane_successes = torch.zeros(num_envs, dtype=torch.int64)
        self.lane_terminations = torch.zeros(num_envs, dtype=torch.int64)

    def record(
        self, error: torch.Tensor, success: torch.Tensor, terminated: torch.Tensor, reward: torch.Tensor
    ) -> None:
        self.samples += error.numel()
        self.error_sum += float(error.sum())
        self.return_sum += float(reward.sum())
        self.successes += int(success.sum())
        self.terminations += int(terminated.sum())
        self.terminal_error_sum += float(error[terminated].sum())
        self.lane_successes.add_(success.to(dtype=torch.int64, device="cpu"))
        self.lane_terminations.add_(terminated.to(dtype=torch.int64, device="cpu"))

    def result(self) -> dict[str, Any]:
        return {
            "goals_total": self.successes,
            "goals_per_env": self.successes / self.num_envs,
            "lanes_with_success_fraction": float((self.lane_successes > 0).float().mean()),
            "lanes_with_termination_fraction": float((self.lane_terminations > 0).float().mean()),
            "goals_per_lane": self.lane_successes.tolist(),
            "terminations_per_lane": self.lane_terminations.tolist(),
            "terminations_total": self.terminations,
            "terminations_per_env": self.terminations / self.num_envs,
            "mean_orientation_error_rad": self.error_sum / self.samples,
            "mean_terminal_orientation_error_rad": (
                self.terminal_error_sum / self.terminations if self.terminations else None
            ),
            "mean_return_per_env": self.return_sum / self.num_envs,
            "transition_samples": self.samples,
        }


class EvaluationReorientEnv(ManagerEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.evaluation = CubeStatistics(self.num_envs)
        self.reward_term_sums = {name: 0.0 for name in self.cfg.reward_cfgs()}

    def compute_transition(self, state) -> None:
        super().compute_transition(state)
        goal = self.command_terms["reorient"]
        for name, values in state.reward_terms.items():
            self.reward_term_sums[name] += float(values.sum())
        self.evaluation.record(
            goal.ori_error,
            goal.success_achieved,
            state.terminated | self.engine_error_mask,
            state.reward,
        )


def evaluate(
    checkpoint: Path | None,
    num_envs: int,
    steps: int,
    seed: int,
    mode: str = "checkpoint",
    task_config: Path | None = None,
) -> dict[str, Any]:
    if num_envs < 1 or steps < 1:
        raise ValueError("num_envs and steps must be positive")
    torch.manual_seed(seed)
    cfg = make_reorient_cfg().for_evaluation()
    env = EvaluationReorientEnv(cfg, num_envs=num_envs, seed=seed, headless=True)
    state = env.reset()
    policy = load_policy(
        checkpoint,
        task_config,
        state.obs.policy.shape[-1],
        env.action_space.shape[0],
        mode,
        "wuji-hand2-reorient",
        num_envs,
    )
    with torch.inference_mode():
        for _ in range(steps):
            state = env.step(policy(state.obs.policy, state.done))
    hand = cfg.events["hand"].params
    physics = cfg.shared["physics"]
    ranges = (
        physics.kp_log_uniform_scale,
        physics.damping_log_uniform_scale,
        physics.sliding_friction_uniform_scale,
        physics.mass_uniform_scale,
        physics.com_uniform_offset,
        *physics.size_scale_ranges,
    )
    return {
        "task": "wuji-hand2-reorient",
        "protocol": "continuous_goals_v1",
        "metric_note": "lanes_with_success_fraction is at-least-one coverage, not per-target trial success rate",
        "mode": mode,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "task_config": str(task_config) if task_config else None,
        "seed": seed,
        "num_envs": num_envs,
        "control_steps": steps,
        "control_dt": cfg.ctrl_dt,
        "statistics_timing": "transition before auto-reset; old goal evaluated by command.update",
        "evaluation_scene": {
            "joint_reset_noise": not torch.equal(hand["offset_lower"], hand["offset_upper"]),
            "policy_noise": cfg.observations["policy"].enable_corruption,
            "physics_randomization": "dynamics" in cfg.events
            or "surfaces" in cfg.events
            or "surface_jitter" in cfg.events
            or any(low != high for low, high in ranges),
            "sim_dt": cfg.sim.dt,
            "scene_sha256": hashlib.sha256(Path(cfg.scene.file).read_bytes()).hexdigest(),
            "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "reward_terms_return_per_env": {name: total / num_envs for name, total in env.reward_term_sums.items()},
        "reward_terms_note": "Weighted and dt-integrated contributions over the same fixed horizon as mean_return_per_env",
        **env.evaluation.result(),
    }


def argument_parser(description: str, *, auto_task: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    if auto_task:
        parser.add_argument("checkpoint", type=Path, help="Trusted APPO checkpoint from a Wuji training run")
    else:
        parser.add_argument("checkpoint", type=Path, nargs="?")
        parser.add_argument("--mode", choices=("checkpoint", "zero", "untrained"), default="checkpoint")
    parser.add_argument("--task-config", type=Path, help="Override the run's task_config.yaml")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--output", type=Path, required=not auto_task, help="JSON result path")
    return parser


def save_result(result: dict[str, Any], output: Path, *, print_json: bool = True) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    output.write_text(text)
    if print_json:
        print(text, end="")


def main() -> None:
    args = argument_parser(__doc__).parse_args()
    result = evaluate(args.checkpoint, args.num_envs, args.steps, args.seed, args.mode, args.task_config)
    save_result(result, args.output)


if __name__ == "__main__":
    main()
