"""Full-clip pen evaluation: uniform clip selection always begins at frame zero."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.math.quaternion import inverse, mul, rotate_inverse, rotate_vector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES, LINK_NAMES
from wuji_mxlab.tasks.pen_spin.mdp.helpers import world_points_to_wrist_local
from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import pen_evaluation_cfg
from wuji_mxlab.utils.play_runner import load_actor


class PenStatistics:
    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.samples = 0
        self.position_sum = 0.0
        self.shaft_sum = 0.0
        self.joint_rms_sum = 0.0
        self.link_mean_sum = 0.0
        self.return_sum = 0.0
        self.completed = 0
        self.failed = 0
        self.timeouts = 0
        self.terminal_position_sum = 0.0
        self.last_done = torch.zeros(num_envs, dtype=torch.bool)

    def record(
        self,
        position: torch.Tensor,
        shaft: torch.Tensor,
        reference_end: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        reward: torch.Tensor,
        *,
        joint_rms: torch.Tensor,
        link_mean: torch.Tensor,
    ) -> None:
        self.last_done.copy_(terminated | truncated)
        self.samples += position.numel()
        self.position_sum += float(position.sum())
        self.shaft_sum += float(shaft.sum())
        self.joint_rms_sum += float(joint_rms.sum())
        self.link_mean_sum += float(link_mean.sum())
        self.return_sum += float(reward.sum())
        self.completed += int((reference_end & ~terminated).sum())
        self.failed += int(terminated.sum())
        self.timeouts += int((truncated & ~reference_end & ~terminated).sum())
        self.terminal_position_sum += float(position[terminated].sum())

    def result(self) -> dict[str, Any]:
        ended = self.completed + self.failed + self.timeouts
        return {
            "full_clips_completed": self.completed,
            "failed_episodes": self.failed,
            "budget_timeout_episodes": self.timeouts,
            "ended_episodes": ended,
            "whole_clip_completion_rate": self.completed / ended if ended else None,
            "completion_rate_denominator": "ended full-start episodes only; unfinished budget tails excluded",
            "unfinished_episode_tails": int((~self.last_done).sum()),
            "mean_position_error_m": self.position_sum / self.samples,
            "mean_shaft_error_rad": self.shaft_sum / self.samples,
            "mean_joint_rms_rad": self.joint_rms_sum / self.samples,
            "mean_link_error_m": self.link_mean_sum / self.samples,
            "mean_failed_terminal_position_error_m": self.terminal_position_sum / self.failed if self.failed else None,
            "mean_return_per_env": self.return_sum / self.num_envs,
            "transition_samples": self.samples,
        }


class EvaluationPenEnv(ManagerEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        joints = JointSelector(entity=None, names=JOINT_NAMES)
        obj = LinkSelector(entity=None, names="cube")
        palm = LinkSelector(entity=None, names="right_palm_link")
        self.evaluation_reads = self.sim.compile_reads(
            {
                "joint_pos": joints.position,
                "link_pos": LinkSelector(entity=None, names=LINK_NAMES).position,
                "object_pos": obj.position,
                "object_quat": obj.quaternion,
                "palm_pos": palm.position,
                "palm_quat": palm.quaternion,
            }
        )
        self.evaluation = PenStatistics(self.num_envs)
        self._evaluated_position = torch.zeros(self.num_envs)
        self._evaluated_shaft = torch.zeros(self.num_envs)
        self._evaluated_joint_rms = torch.zeros(self.num_envs)
        self._evaluated_link_mean = torch.zeros(self.num_envs)
        self.failure_reasons = dict.fromkeys(("position", "shaft", "engine"), 0)
        self.multiple_failure_reasons = 0

    def _post_physics(self, state) -> None:
        super()._post_physics(state)
        # Fresh physics, before command.advance publishes the NEXT reference.
        motion = self.command_terms["motion"]
        self.evaluation_reads.execute()
        joint_error = self.evaluation_reads.view("joint_pos") - motion.joint_pos
        self._evaluated_joint_rms.copy_(joint_error.square().mean(-1).sqrt())
        links = world_points_to_wrist_local(
            link_pos=self.evaluation_reads.view("link_pos"),
            palm_pos=self.evaluation_reads.view("palm_pos"),
            palm_quat=self.evaluation_reads.view("palm_quat"),
        )
        self._evaluated_link_mean.copy_((links - motion.link_pos).norm(dim=-1).mean(-1))
        pos = rotate_inverse(
            self.evaluation_reads.view("palm_quat"),
            self.evaluation_reads.view("object_pos") - self.evaluation_reads.view("palm_pos"),
        )
        quat = mul(inverse(self.evaluation_reads.view("palm_quat")), self.evaluation_reads.view("object_quat"))
        self._evaluated_position.copy_((pos - motion.object_pose[:, :3]).norm(dim=-1))
        axis = torch.zeros_like(pos)
        axis[:, 0] = 1
        cosine = (rotate_vector(quat, axis) * rotate_vector(motion.object_pose[:, 3:], axis)).sum(-1)
        self._evaluated_shaft.copy_(torch.acos(cosine.clamp(-1, 1)))

    def _update_truncate(self) -> None:
        super()._update_truncate()
        masks = torch.stack(
            (
                self.state.metrics["position"].bool(),
                self.state.metrics["shaft"].bool(),
                self.engine_error_mask,
            ),
            dim=-1,
        )
        for index, name in enumerate(self.failure_reasons):
            self.failure_reasons[name] += int((masks[:, index] & self.state.terminated).sum())
        self.multiple_failure_reasons += int(((masks.sum(-1) > 1) & self.state.terminated).sum())
        self.evaluation.record(
            self._evaluated_position,
            self._evaluated_shaft,
            self.state.metrics["reference_end"].bool(),
            self.state.terminated,
            self.state.truncated,
            self.state.reward,
            joint_rms=self._evaluated_joint_rms,
            link_mean=self._evaluated_link_mean,
        )


def evaluate(
    checkpoint: Path | None,
    num_envs: int,
    steps: int,
    seed: int,
    mode: str = "checkpoint",
    task_config: Path | None = None,
    single_axis: bool = False,
    sim_dt: float = 0.005,
) -> dict[str, Any]:
    if num_envs < 1 or steps < 1:
        raise ValueError("num_envs and steps must be positive")
    torch.manual_seed(seed)
    task, cfg = pen_evaluation_cfg(single_axis=single_axis)
    import math

    if not math.isfinite(sim_dt) or sim_dt <= 0 or not math.isclose(cfg.ctrl_dt / sim_dt, round(cfg.ctrl_dt / sim_dt)):
        raise ValueError("sim_dt must be finite, positive and divide the control period")
    cfg.sim.dt = sim_dt
    # Local evaluation config only. Uniform mode samples a clip, not a frame:
    # SingleHandTrackingCommand.reset explicitly sets time_steps=0.
    cfg.commands["motion"].trajectory_sampling_mode = "uniform"
    cfg.commands["motion"].first_frame_hold_prob = 0.0
    env = EvaluationPenEnv(cfg, num_envs=num_envs, seed=seed, headless=True)
    state = env.reset()
    assert torch.all(env.command_terms["motion"].time_steps == 0)
    actor = load_actor(checkpoint, task_config, state.obs.policy.shape[-1], env.action_space.shape[0], mode, task)
    with torch.inference_mode():
        for _ in range(steps):
            action = torch.zeros(num_envs, env.action_space.shape[0]) if actor is None else actor.mean(state.obs.policy)
            state = env.step(action)
    return {
        "task": task,
        "recipe_path": cfg.commands["motion"].recipe_path,
        "mode": mode,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "task_config": str(task_config) if task_config else None,
        "seed": seed,
        "num_envs": num_envs,
        "control_steps": steps,
        "control_dt": cfg.ctrl_dt,
        "sim_dt": cfg.sim.dt,
        "physics_substeps": cfg.sim_substeps,
        "start_mode": "uniform_clip_first_frame_no_hold",
        "statistics_timing": "fresh physics vs evaluated reference before advance; outcomes before auto-reset",
        "failure_reasons": env.failure_reasons,
        "multiple_failure_reasons": env.multiple_failure_reasons,
        "failure_reason_accounting": "non-exclusive counts before auto-reset; simultaneous causes may overlap",
        **env.evaluation.result(),
    }


def main() -> None:
    from evaluate_reorient import argument_parser, save_result

    parser = argument_parser(__doc__)
    parser.add_argument(
        "--single-axis",
        action="store_true",
        help="Evaluate single-axis recipe instead of the default continuous multi-axis recipe",
    )
    parser.add_argument("--sim-dt", type=float, default=0.005, help="Evaluation physics timestep (default: 0.005 s)")
    parser.add_argument("--perturbation-manifest", type=Path, help="Fixed per-clip reset/freeze evaluation cases")
    parser.add_argument("--case-id", action="append", help="Select manifest case IDs (repeatable)")
    parser.add_argument("--create-perturbation-manifest", type=Path, help="Write default fixed cases and exit")
    args = parser.parse_args()
    if args.create_perturbation_manifest is not None:
        from pen_robustness import generate_manifest

        from wuji_mxlab.tasks.pen_spin.tooling.clip_store import DATA_ROOT

        generate_manifest(
            args.create_perturbation_manifest,
            DATA_ROOT / "rawdata/clips",
            "01_single_axis" if args.single_axis else "03_continuous_multi_axis",
            args.seed,
        )
        return
    if args.perturbation_manifest is not None:
        from pen_robustness import evaluate_manifest

        result = evaluate_manifest(
            checkpoint=args.checkpoint,
            manifest_path=args.perturbation_manifest,
            output=args.output,
            mode=args.mode,
            task_config=args.task_config,
            single_axis=args.single_axis,
            sim_dt=args.sim_dt,
            case_ids=args.case_id,
        )
        save_result(result, args.output)
        return
    if args.case_id:
        parser.error("--case-id requires --perturbation-manifest")
    result = evaluate(
        args.checkpoint,
        args.num_envs,
        args.steps,
        args.seed,
        args.mode,
        args.task_config,
        args.single_axis,
        args.sim_dt,
    )
    save_result(result, args.output)


if __name__ == "__main__":
    main()
