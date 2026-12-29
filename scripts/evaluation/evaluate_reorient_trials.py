"""Strict single-target MotrixSim trials, not an equivalent MuJoCo score.

Protocol v2 conditions uniform SO(3) goals on initial distance >=90 degrees.
Each lane has one independently reset trial. Completed lanes stop contributing
statistics (their independent physics still runs until every lane finishes).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from motrix_env_core.array.env import ArrayEnvState
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from reorient_scoring import TrialStatistics, control_budget, verify_initial_state

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES
from wuji_mxlab.utils.play_runner import load_policy

if TYPE_CHECKING:
    from wuji_mxlab.evaluation_cases import EvaluationCases

from motrix_env_core.manager.env import ManagerEnv

from wuji_mxlab.tasks.reorient.math import quat_error_magnitude, random_quat_from_uniform
from wuji_mxlab.tasks.reorient.reorient_env_cfg import make_reorient_cfg

PROTOCOL_VERSION = "motrixsim-single-target-v2-strict-initial-angle"


def validate_min_angle(angle: float) -> None:
    if not math.isfinite(angle) or not 0 <= angle < math.pi:
        raise ValueError("min initial goal angle must be finite and in [0, pi)")


def sample_trial_goals(
    object_quat: torch.Tensor,
    min_angle: float,
    generator: torch.Generator,
    max_attempts: int = 10_000,
) -> torch.Tensor:
    """Bounded rejection preserves Haar-uniform SO(3) conditioned on distance.

    An exhausted bound raises, never substitutes a biased fixed-axis fallback.
    Near-pi settings are valid but can exhaust this explicit safety bound.
    """
    validate_min_angle(min_angle)
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    goals = torch.empty_like(object_quat)
    pending = torch.arange(object_quat.shape[0], device=object_quat.device)
    for _ in range(max_attempts):
        if pending.numel() == 0:
            return goals
        candidates = random_quat_from_uniform(
            torch.rand(
                pending.numel(),
                3,
                generator=generator,
                device=object_quat.device,
                dtype=object_quat.dtype,
            )
        )
        accepted = quat_error_magnitude(object_quat[pending], candidates) >= min_angle
        goals[pending[accepted]] = candidates[accepted]
        pending = pending[~accepted]
    if pending.numel():
        raise RuntimeError(f"Goal rejection limit ({max_attempts}) exhausted for {pending.numel()} lanes")
    return goals


class TrialEnv(ManagerEnv):
    def __init__(self, *args, min_goal_angle: float = math.pi / 2, cases: EvaluationCases | None = None, **kwargs):
        self.cases = cases
        validate_min_angle(min_goal_angle)
        self.min_goal_angle = min_goal_angle
        super().__init__(*args, **kwargs)
        command = self.command_terms["reorient"]
        self.trials = TrialStatistics(
            self.num_envs, command.success_threshold, command.success_hold_steps, self.cfg.ctrl_dt
        )
        self._goal_rng = torch.Generator(device="cpu").manual_seed(self._build_seed + 37)
        self._trial_step = 1
        joints = JointSelector(entity=None, names=JOINT_NAMES)
        obj = LinkSelector(entity=None, names="cube")
        self.trial_reads = self.sim.compile_reads(
            {
                "joint_pos": joints.position,
                "joint_vel": joints.velocity,
                "object_pos": obj.position,
                "object_quat": obj.quaternion,
                "object_linvel": obj.linear_velocity,
                "object_angvel": obj.angular_velocity,
            }
        )
        self._case_write = None
        if cases is not None:
            if cases.num_cases != self.num_envs:
                raise ValueError("case count must match environment lanes")
            joint_writes = self.cfg.events["hand"].params["sim_writes"]
            cube = BodySelector(entity=None, names=("cube",))
            self._case_write = self.sim.compile_writes(
                {
                    "joint_pos": joint_writes["position"],
                    "joint_vel": joint_writes["velocity"],
                    "position": cube.write.position,
                    "rotation": cube.write.quaternion,
                    "linear": cube.write.linear_velocity,
                    "angular": cube.write.angular_velocity,
                },
                reset=False,
            )
            self._case_write.buffer("joint_pos").copy_(cases.joint_pos)
            self._case_write.buffer("joint_vel").copy_(cases.joint_vel)
            self._case_write.buffer("position")[:, 0].copy_(cases.object_pose[:, :3])
            self._case_write.buffer("rotation")[:, 0].copy_(cases.object_pose[:, 3:])
            self._case_write.buffer("linear")[:, 0].copy_(cases.object_linvel)
            self._case_write.buffer("angular")[:, 0].copy_(cases.object_angvel)

    def _reset_sim_rows(self, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        super()._reset_sim_rows(env_ids, episode_reset)
        # Simulator reset writes AND read refresh have now completed. Replace
        # initial goal here, before reset observation publication repeat-fills
        # the manager-owned policy and value histories.
        goal = self.command_terms["reorient"]
        if self._case_write is not None:
            self._case_write.execute(env_ids)
            self._refresh_sim_reads(env_ids)
        self.trial_reads.execute(env_ids)
        object_quat = self.trial_reads.view("object_quat")[env_ids]
        if self.cases is None:
            goal.command[env_ids] = sample_trial_goals(object_quat, self.min_goal_angle, self._goal_rng)
        else:
            goal.command[env_ids] = self.cases.goal_quat[env_ids]
        angle = quat_error_magnitude(object_quat, goal.command[env_ids])
        self.trials.initialize(env_ids, angle)
        # The next full observation backfills reset rows with this goal.

    def _reset_done_envs(self) -> None:
        # Only statistics freeze. Independent done-lane physics can continue.
        return None

    def compute_transition(self, state: ArrayEnvState) -> None:
        super().compute_transition(state)
        numerical = state.metrics["nonfinite"]
        terminated = state.terminated | self.engine_error_mask
        if self.cases is not None:
            self.trial_reads.execute()
            self.trials.fixed_step(
                self.cases,
                self.trial_reads.view("object_pos"),
                self.trial_reads.view("object_quat"),
                terminated,
                numerical,
                self._trial_step,
                self.engine_error_mask,
            )
        else:
            command = self.command_terms["reorient"]
            self.trials.transition(
                command.ori_error,
                command.within_threshold,
                command.success_achieved,
                terminated,
                self._trial_step,
                cage=state.metrics["cage_drop"],
                numerical=numerical,
                engine=self.engine_error_mask,
            )
        self._trial_step += 1


def capture_initial_state(env: TrialEnv, cases: EvaluationCases) -> dict[str, Any]:
    """Own the measured simulator reads immediately after the initial reset, before step."""
    measured = {
        "joint_pos": env.trial_reads.view("joint_pos").clone(),
        "joint_vel": env.trial_reads.view("joint_vel").clone(),
        "object_pose": torch.cat(
            (env.trial_reads.view("object_pos"), env.trial_reads.view("object_quat")), dim=-1
        ).clone(),
        "object_linvel": env.trial_reads.view("object_linvel").clone(),
        "object_angvel": env.trial_reads.view("object_angvel").clone(),
        "goal_quat": env.command_terms["reorient"].command.clone(),
    }
    return verify_initial_state(measured, cases)


def evaluate(
    checkpoint: Path | None,
    num_envs: int | None = None,
    timeout_s: float = 14.0,
    seed: int = 101,
    mode: str = "checkpoint",
    task_config: Path | None = None,
    min_goal_angle_deg: float = 90.0,
    cases_path: Path | None = None,
    trace: Path | None = None,
) -> dict[str, Any]:
    cases = None
    if cases_path is not None:
        from wuji_mxlab.evaluation_cases import load_cases

        cases = load_cases(cases_path)
        if num_envs is not None and num_envs != cases.num_cases:
            raise ValueError("Explicit num_envs conflicts with manifest case count")
        num_envs = cases.num_cases
    elif num_envs is None:
        num_envs = 100
    if num_envs < 1:
        raise ValueError("num_envs must be positive")
    min_angle = math.radians(min_goal_angle_deg)
    validate_min_angle(min_angle)
    torch.manual_seed(seed)
    cfg = make_reorient_cfg().for_evaluation()
    budget = control_budget(timeout_s, cfg.ctrl_dt)
    if cases is not None:
        cfg.terminations.pop("cage_drop")
    env = TrialEnv(cfg, num_envs=num_envs, seed=seed, headless=True, min_goal_angle=min_angle, cases=cases)
    state = env.reset()
    initial_verification = capture_initial_state(env, cases) if cases is not None else None
    policy = load_policy(
        checkpoint,
        task_config,
        state.obs.policy.shape[-1],
        env.action_space.shape[0],
        mode,
        "wuji-hand2-reorient",
        num_envs,
    )
    if trace is not None:
        from cube_trace import CubeTrace
        from motrix_env_core.sim.selection.actuator import ActuatorSelector
        from motrix_env_core.sim.selection.sensor import SensorSelector

        from wuji_mxlab.tasks.reorient.sensors import TIP_GEOMS, contact_found

        if cases is None:
            raise ValueError("--trace requires --cases")
        recorder = CubeTrace()
        names = tuple(f"{name}_actuator" for name in JOINT_NAMES)
        reads = env.sim.compile_reads(
            {
                "torque": SensorSelector(names=tuple(f"force_{name}" for name in names)).values,
                "limits": ActuatorSelector(entity=None, names=names).force_range,
                "contacts": contact_found(TIP_GEOMS),
            }
        )
    executed = 0
    with torch.inference_mode():
        for _ in range(budget):
            if not env.trials.active.any():
                break
            action = policy(state.obs.policy, state.done)
            state = env.step(action)
            if trace is not None:
                reads.execute()
                recorder.record(
                    action=action,
                    target=env.action_terms["joint_pos"].processed_action,
                    q=env.trial_reads.view("object_quat"),
                    vel=env.trial_reads.view("object_linvel"),
                    omega=env.trial_reads.view("object_angvel"),
                    joint_v=env.trial_reads.view("joint_vel"),
                    torque=reads.view("torque").reshape(num_envs, 20),
                    limits=reads.view("limits").abs().amax(-1),
                    contact=(reads.view("contacts").reshape(num_envs, 5, 2) > 0).any(-1),
                    detach=state.metrics["step/palm_detach_frequency"],
                    collision=state.metrics["step/finger_collision_frequency"],
                )
            executed += 1
    if trace is not None:
        recorder.save(trace)
    env.trials.timeout(executed)
    statistics = env.trials.fixed_result() if cases is not None else env.trials.result()
    return {
        "protocol_version": "wuji-hand2-common-cases-v1" if cases is not None else PROTOCOL_VERSION,
        "cases_path": str(cases_path) if cases_path is not None else None,
        "cases_sha256": cases.sha256 if cases is not None else None,
        "case_ids": list(cases.case_ids) if cases is not None else None,
        "initial_state_verification": initial_verification,
        "task": "wuji-hand2-reorient",
        "mode": mode,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "seed": seed,
        "num_envs": num_envs,
        "timeout_s": timeout_s,
        "control_steps": budget,
        "executed_control_steps": executed,
        "effective_timeout_s": budget * cfg.ctrl_dt,
        "min_goal_angle_deg": min_goal_angle_deg,
        "goal_sampling": (
            "manifest world-frame goals; no resampling"
            if cases is not None
            else "uniform SO(3) conditioned on initial angle >= minimum; bounded rejection"
        ),
        "success_threshold_rad": cfg.commands["reorient"].success_threshold,
        "success_hold_steps": cfg.commands["reorient"].success_hold_steps,
        "statistics_timing": "old target transition before reset; done-lane statistics frozen, no second trial",
        "step_convention": "completed control transitions: first endpoint step=1 at t=control_dt",
        "error_weighting": "finite active lane-transition samples; min includes initial state; nonfinite errors=null",
        "benchmark_note": (
            "Shared fixed cases and world-Z-drop criterion; backend dynamics and policies still differ"
            if cases is not None
            else "MotrixSim trial diagnostic, cage failure criterion; not equivalent to MuJoCo eval_core"
        ),
        **({"physics_dt": cfg.sim.dt, "control_dt": cfg.ctrl_dt} if trace is not None else {}),
        **statistics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--mode", choices=("checkpoint", "zero", "untrained"), default="checkpoint")
    parser.add_argument("--task-config", type=Path)
    parser.add_argument("--num-envs", type=int, default=None, help="Default: manifest count, or 100 without --cases")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--timeout-s", type=float, default=14.0)
    parser.add_argument("--min-goal-angle-deg", type=float, default=90.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(
        args.checkpoint,
        args.num_envs,
        args.timeout_s,
        args.seed,
        args.mode,
        args.task_config,
        args.min_goal_angle_deg,
        args.cases,
        args.trace,
    )
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
