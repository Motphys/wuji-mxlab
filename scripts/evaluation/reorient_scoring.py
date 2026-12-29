"""Backend-independent single-target trial timing and scoring."""

import math
from typing import Any

import torch

from wuji_mxlab.evaluation_cases import EvaluationCases, quat_error_magnitude


def control_budget(timeout_s: float, dt: float) -> int:
    if not math.isfinite(timeout_s) or timeout_s <= 0 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("timeout and control dt must be finite and positive")
    # At most one control interval beyond the requested duration. Near-integer
    # ratios tolerate representation noise, not arbitrary substep truncation.
    ratio = timeout_s / dt
    rounded = round(ratio)
    return max(1, rounded if math.isclose(ratio, rounded, rel_tol=0, abs_tol=1e-10) else math.ceil(ratio))


class TrialStatistics:
    def __init__(self, num_envs: int, threshold: float, hold_steps: int, dt: float):
        self.num_envs = num_envs
        self.threshold = threshold
        self.hold_steps = hold_steps
        self.dt = dt
        self.active = torch.ones(num_envs, dtype=torch.bool)
        self.first_threshold_step = torch.full((num_envs,), -1, dtype=torch.int64)
        self.hold_success_step = torch.full((num_envs,), -1, dtype=torch.int64)
        self.drop_step = torch.full((num_envs,), -1, dtype=torch.int64)
        self.failure_step = torch.full((num_envs,), -1, dtype=torch.int64)
        self.timeout_step = torch.full((num_envs,), -1, dtype=torch.int64)
        self.initial_error = torch.full((num_envs,), float("nan"))
        self.min_error = torch.full((num_envs,), float("inf"))
        self.final_error = torch.full((num_envs,), float("nan"))
        self.failure_cause = [None] * num_envs
        self.errors: list[float] = []
        self.steps = 0
        self.hold_count = torch.zeros(num_envs, dtype=torch.long)

    def initialize(self, env_ids: torch.Tensor, error: torch.Tensor) -> None:
        self.initial_error[env_ids] = error
        self.min_error[env_ids] = error
        self.final_error[env_ids] = error

    def fixed_step(
        self,
        cases: EvaluationCases,
        position: torch.Tensor,
        quat: torch.Tensor,
        terminated: torch.Tensor,
        numerical: torch.Tensor,
        step: int,
        engine: torch.Tensor | None = None,
    ) -> None:
        """Score the post-physics pose against the original goal, never a resampled one."""
        error = quat_error_magnitude(quat, cases.goal_quat)
        hit = error < self.threshold
        self.hold_count = torch.where(hit & self.active, self.hold_count + 1, 0)
        self.transition(
            error,
            hit,
            self.hold_count >= self.hold_steps,
            terminated,
            step,
            cage=torch.zeros_like(terminated),
            numerical=numerical,
            engine=engine,
            height_drop=position[:, 2] < cases.object_pose[:, 2] - 0.15,
        )

    def fixed_result(self) -> dict[str, Any]:
        result = self.result()
        result["drop_trials_definition"] = "world cube Z < manifest initial Z - 0.15m; numerical/engine separate"
        result["failure_counts"]["height_drop"] = self.failure_cause.count("height_drop")
        return result

    def transition(
        self,
        error: torch.Tensor,
        threshold_hit: torch.Tensor,
        hold_success: torch.Tensor,
        terminated: torch.Tensor,
        step: int,
        *,
        cage: torch.Tensor | None = None,
        numerical: torch.Tensor | None = None,
        engine: torch.Tensor | None = None,
        height_drop: torch.Tensor | None = None,
    ) -> None:
        """Failure precedence: engine > numerical > cage > unknown termination.

        Legacy calls without cause masks treat termination as cage for backwards
        compatibility. Real evaluator always supplies all three cause masks.
        """
        if step < 1:
            raise ValueError("transition step is a positive completed-control-step count")
        ids = torch.nonzero(self.active, as_tuple=False).flatten()
        if ids.numel() == 0:
            return
        finite = torch.isfinite(error)
        numerical = ~finite if numerical is None else numerical | ~finite
        engine = torch.zeros_like(terminated) if engine is None else engine
        cage = terminated & ~numerical & ~engine if cage is None else cage
        height_drop = torch.zeros_like(terminated) if height_drop is None else height_drop
        failed = terminated | numerical | engine | cage | height_drop
        finite_ids = ids[finite[ids]]
        self.errors.extend(error[finite_ids].detach().cpu().tolist())
        self.min_error[finite_ids] = torch.minimum(self.min_error[finite_ids], error[finite_ids])
        self.final_error[ids] = error[ids]
        first = ids[threshold_hit[ids] & finite[ids] & ~failed[ids] & (self.first_threshold_step[ids] < 0)]
        self.first_threshold_step[first] = step
        failures = ids[failed[ids]]
        self.failure_step[failures] = step
        for lane in failures.tolist():
            cause = (
                "engine"
                if engine[lane]
                else "numerical"
                if numerical[lane]
                else "height_drop"
                if height_drop[lane]
                else "cage"
                if cage[lane]
                else "other"
            )
            self.failure_cause[lane] = cause
            if cause in ("cage", "height_drop"):
                self.drop_step[lane] = step
        succeeded = ids[hold_success[ids] & ~failed[ids]]
        self.hold_success_step[succeeded] = step
        self.active[failures] = False
        self.active[succeeded] = False
        self.steps = max(self.steps, step)

    def timeout(self, step: int) -> None:
        ids = torch.nonzero(self.active, as_tuple=False).flatten()
        self.timeout_step[ids] = step
        self.active[ids] = False

    def result(self) -> dict[str, Any]:
        def values(tensor: torch.Tensor) -> list[float | None]:
            return [float(x) if math.isfinite(float(x)) else None for x in tensor]

        def times(tensor: torch.Tensor) -> list[float | None]:
            return [int(x) * self.dt if x >= 0 else None for x in tensor]

        completed = self.hold_success_step >= 0
        first = self.first_threshold_step[self.first_threshold_step >= 0]
        hold = self.hold_success_step[completed]
        return {
            "trials": self.num_envs,
            "completed_trials": int(completed.sum()),
            "drop_trials": int((self.drop_step >= 0).sum()),
            "drop_trials_definition": "cage failures only; numerical/engine failures are not drops",
            "failed_trials": int((self.failure_step >= 0).sum()),
            "failure_counts": {
                cause: self.failure_cause.count(cause) for cause in ("cage", "numerical", "engine", "other")
            },
            "failure_causes": self.failure_cause,
            "timeout_trials": int((self.timeout_step >= 0).sum()),
            "completion_rate": float(completed.float().mean()),
            "first_threshold_rate": float((self.first_threshold_step >= 0).float().mean()),
            "mean_first_threshold_time_s": float(first.double().mean() * self.dt) if first.numel() else None,
            "mean_hold_success_time_s": float(hold.double().mean() * self.dt) if hold.numel() else None,
            "first_threshold_steps": self.first_threshold_step.tolist(),
            "hold_success_steps": self.hold_success_step.tolist(),
            "drop_steps": self.drop_step.tolist(),
            "failure_steps": self.failure_step.tolist(),
            "timeout_steps": self.timeout_step.tolist(),
            "first_threshold_times_s": times(self.first_threshold_step),
            "hold_success_times_s": times(self.hold_success_step),
            "initial_goal_angles_rad": values(self.initial_error),
            "min_orientation_errors_rad": values(self.min_error),
            "final_orientation_errors_rad": values(self.final_error),
            "mean_active_orientation_error_rad": sum(self.errors) / len(self.errors) if self.errors else None,
            "finite_error_samples": len(self.errors),
        }


def verify_initial_state(measured: dict[str, torch.Tensor], cases: EvaluationCases) -> dict[str, Any]:
    errors = {
        "joint_pos": float((measured["joint_pos"] - cases.joint_pos).abs().max()),
        "joint_vel": float((measured["joint_vel"] - cases.joint_vel).abs().max()),
        "object_position_m": float((measured["object_pose"][:, :3] - cases.object_pose[:, :3]).abs().max()),
        "object_orientation_rad": float(
            quat_error_magnitude(measured["object_pose"][:, 3:], cases.object_pose[:, 3:]).max()
        ),
        "object_linvel": float((measured["object_linvel"] - cases.object_linvel).abs().max()),
        "object_angvel": float((measured["object_angvel"] - cases.object_angvel).abs().max()),
        "goal_orientation_rad": float(quat_error_magnitude(measured["goal_quat"], cases.goal_quat).max()),
    }
    return {
        "timing": "after initial reset/read/history publication; before first physics step",
        "frame": "world",
        "quaternion": "xyzw (sign canonicalization allowed)",
        "case_ids": list(cases.case_ids),
        "measured": {key: value.tolist() for key, value in measured.items()},
        "manifest_max_abs_errors": errors,
        "all_within_1e-5": all(math.isfinite(value) and value <= 1e-5 for value in errors.values()),
    }
