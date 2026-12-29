"""Fixed-manifest pen perturbation trials; simulator imports stay inside the runner.

Steps are zero-based evaluated reference frames. A freeze at step 100 affects
frames [100, 105) for duration 5; frame zero cannot freeze an invalid target.
No retries, asynchronous scheduling, training edits or additional DR are used.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES
from wuji_mxlab.tasks.pen_spin.tooling.clip_store import discover_clips

if TYPE_CHECKING:
    from wuji_mxlab.tasks.pen_spin.mdp.actions import SingleHandResidualEMAAction

SCHEMA = "wuji_pen_robustness:1"
PROTOCOL = "pen-fixed-cases-v1"
DEFAULT_GROUP = "03_continuous_multi_axis"
FREEZE_JOINTS = ("right_finger1_joint2", "right_finger2_joint2", "right_finger3_joint2")


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class FreezeEvent:
    start_step: int
    duration_steps: int
    joint_names: tuple[str, ...]


@dataclass(frozen=True)
class PerturbationCase:
    case_id: str
    clip_id: str
    npz_sha256: str
    seed: int
    axial_slide_m: float
    roll_deg: float
    freeze_schedule: tuple[FreezeEvent, ...]

    @property
    def group(self) -> str:
        reset = self.axial_slide_m != 0 or self.roll_deg != 0
        return (
            "combined"
            if reset and self.freeze_schedule
            else "reset"
            if reset
            else "freeze"
            if self.freeze_schedule
            else "nominal"
        )


def load_manifest(path: str | Path, clips_root: str | Path | None = None) -> tuple[PerturbationCase, ...]:
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict) or set(payload) != {"schema", "cases"} or payload["schema"] != SCHEMA:
        raise ValueError("invalid manifest schema/fields")
    if not isinstance(payload["cases"], list) or not payload["cases"]:
        raise ValueError("manifest cases must be a nonempty array")
    inventory = {clip.clip_id: clip for clip in discover_clips(clips_root)}
    cases = []
    seen = set()
    fields = {"case_id", "clip_id", "npz_sha256", "seed", "axial_slide_m", "roll_deg", "freeze_schedule"}
    for raw in payload["cases"]:
        if not isinstance(raw, dict) or set(raw) != fields:
            raise ValueError("invalid case fields")
        cid = raw["case_id"]
        if not isinstance(cid, str) or not cid or cid in seen:
            raise ValueError("case_id must be unique and nonempty")
        seen.add(cid)
        clip = inventory.get(raw["clip_id"])
        if clip is None or raw["npz_sha256"] != clip.sha256:
            raise ValueError("unknown clip or manifest NPZ hash mismatch")
        _integer(raw["seed"], "seed")
        for name in ("axial_slide_m", "roll_deg"):
            if type(raw[name]) not in (int, float) or not math.isfinite(raw[name]):
                raise ValueError(f"{name} must be finite")
        if not isinstance(raw["freeze_schedule"], list):
            raise ValueError("freeze_schedule must be an array")
        events = []
        for event in raw["freeze_schedule"]:
            if not isinstance(event, dict) or set(event) != {"start_step", "duration_steps", "joint_names"}:
                raise ValueError("invalid freeze fields")
            start = _integer(event["start_step"], "start_step (frame zero forbidden)", 1)
            duration = _integer(event["duration_steps"], "duration_steps", 1)
            names = event["joint_names"]
            if (
                not isinstance(names, list)
                or not names
                or any(n not in JOINT_NAMES for n in names)
                or len(set(names)) != len(names)
            ):
                raise ValueError("freeze joints must be unique canonical names")
            candidate = FreezeEvent(start, duration, tuple(names))
            for other in events:
                if max(start, other.start_step) < min(
                    start + duration, other.start_step + other.duration_steps
                ) and set(names).intersection(other.joint_names):
                    raise ValueError("overlapping freeze events on the same joint")
            events.append(candidate)
        cases.append(
            PerturbationCase(
                cid,
                clip.clip_id,
                clip.sha256,
                raw["seed"],
                float(raw["axial_slide_m"]),
                float(raw["roll_deg"]),
                tuple(events),
            )
        )
    return tuple(cases)


def generate_manifest(
    output: str | Path,
    clips_root: str | Path | None = None,
    group: str = DEFAULT_GROUP,
    seed: int = 101,
) -> dict[str, Any]:
    """Pair each nominal clip with one fixed slide, roll and freeze trial."""
    _integer(seed, "seed")
    clips = [c for c in discover_clips(clips_root) if c.group_id == group]
    if not clips:
        raise ValueError("unknown/empty clip group")
    event = [{"start_step": 100, "duration_steps": 5, "joint_names": list(FREEZE_JOINTS)}]
    profiles_spec = [
        ("nominal", 0.0, 0.0, []),
        ("combined", 0.01, 10.0, event),
    ]
    cases = [
        {
            "case_id": f"{clip.clip_id}:{name}",
            "clip_id": clip.clip_id,
            "npz_sha256": clip.sha256,
            "seed": seed,
            "axial_slide_m": slide,
            "roll_deg": roll,
            "freeze_schedule": schedule,
        }
        for clip in clips
        for name, slide, roll, schedule in profiles_spec
    ]
    payload = {"schema": SCHEMA, "cases": cases}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def configure_case(cfg: Any, case: PerturbationCase, recipe_path: Path, clips_root: str | Path | None) -> None:
    """Evaluation-local deterministic snapshot via saturated degenerate bounds.

    The disturbance strength remains exactly one throughout the trial. The simulator
    applies the sampled pose before the camera reads the refreshed state.
    """
    from wuji_mxlab.tasks.pen_spin.mdp.events import reset_offsets

    cfg.commands["motion"].recipe_path = str(recipe_path)
    cfg.commands["motion"].clips_root = str(clips_root) if clips_root is not None else None
    cfg.commands["motion"].trajectory_sampling_mode = "uniform"
    cfg.commands["motion"].first_frame_hold_prob = 0.0

    # Fixed bounds, including zero for nominal, preserve the same reset RNG path.
    cfg.events["reference"].params["offsets"] = reset_offsets((case.axial_slide_m,) * 2, (case.roll_deg,) * 2)
    cfg.actions["joint_pos"].mask_prob = 0.0


@dataclass
class FreezeController:
    events: tuple[FreezeEvent, ...]
    attempted_events: int = 0
    applied_events: int = 0
    applied_steps: int = 0
    applied_joint_steps: int = 0
    verified_frames: list[int] = field(default_factory=list)
    post_release_observed_steps: int = 0
    _applied: set[int] = field(default_factory=set)

    @staticmethod
    def clear(state: SingleHandResidualEMAAction) -> None:
        state.mask_active.zero_()
        state.mask_remaining.zero_()
        state.mask_dofs.zero_()

    def before_step(self, state: SingleHandResidualEMAAction, step: int) -> None:
        self.clear(state)
        active = [(i, e) for i, e in enumerate(self.events) if e.start_step <= step < e.start_step + e.duration_steps]
        self.attempted_events += sum(e.start_step == step for e in self.events)
        if not active:
            if self.events and step >= max(e.start_step + e.duration_steps for e in self.events):
                self.post_release_observed_steps += 1
            return
        if not bool(state.targets_valid.all()):
            raise RuntimeError("freeze requires valid previous control targets")
        state.mask_active.fill_(True)
        # process decrements before applying: duration+1 at entry is mandatory.
        state.mask_remaining.fill_(max(e.start_step + e.duration_steps - step + 1 for _, e in active))
        for index, event in active:
            for name in event.joint_names:
                state.mask_dofs[:, JOINT_NAMES.index(name)] = True
            if index not in self._applied:
                self._applied.add(index)
                self.applied_events += 1
        self.applied_steps += 1
        self.applied_joint_steps += int(state.mask_dofs.sum())

    def result(self) -> dict[str, Any]:
        return {
            "scheduled_events": len(self.events),
            "attempted_events": self.attempted_events,
            "applied_events": self.applied_events,
            "applied_steps": self.applied_steps,
            "applied_joint_steps": self.applied_joint_steps,
            "post_release_observed_steps": self.post_release_observed_steps,
            "verified_frames": self.verified_frames,
        }


def recovery_summary(case: PerturbationCase, position: list[float], shaft: list[float]) -> dict[str, Any]:
    """Recovery needs disruption, release, and five consecutive in-bound frames.

    Roll is not observable through shaft error; this is position/shaft recovery,
    not axial-roll recovery. Unreached and censored cases remain explicit.
    """
    threshold = {"position_m": 0.02, "shaft_rad": 0.3, "hold_steps": 5}
    if not case.freeze_schedule:
        return {"status": "not_applicable", "eligible": False, **threshold}
    start = min(e.start_step for e in case.freeze_schedule)
    release = max(e.start_step + e.duration_steps for e in case.freeze_schedule)
    if len(position) <= start:
        return {"status": "not_reached", "eligible": False, **threshold}
    inside = [
        math.isfinite(p) and math.isfinite(s) and p <= 0.02 and s <= 0.3 for p, s in zip(position, shaft, strict=True)
    ]
    disrupted = any(not x for x in inside[start:release])
    if not disrupted:
        status = "not_disrupted" if len(position) >= release else "censored"
        return {"status": status, "eligible": False, **threshold}
    held = 0
    for frame in range(release, len(inside)):
        held = held + 1 if inside[frame] else 0
        if held >= 5:
            return {
                "status": "recovered",
                "eligible": True,
                "recovered_frame": frame,
                "steps_after_release": frame - release + 1,
                **threshold,
            }
    return {"status": "censored", "eligible": True, **threshold}


def error_summary(values: list[float]) -> dict[str, float | int | None]:
    finite = sorted(x for x in values if math.isfinite(x))
    if not finite:
        return {"mean": None, "p95": None, "max": None, "finite_samples": 0, "nonfinite_samples": len(values)}
    rank = (len(finite) - 1) * 0.95
    lo, hi = math.floor(rank), math.ceil(rank)
    return {
        "mean": sum(finite) / len(finite),
        "p95": finite[lo] + (finite[hi] - finite[lo]) * (rank - lo),
        "max": finite[-1],
        "finite_samples": len(finite),
        "nonfinite_samples": len(values) - len(finite),
    }


@dataclass
class CaseStatistics:
    case: PerturbationCase
    position: list[float] = field(default_factory=list)
    shaft: list[float] = field(default_factory=list)
    outcome: str = "unfinished"
    terminal_frame: int | None = None
    expected_length: int | None = None

    def record(
        self, position: float, shaft: float, *, terminated: bool, truncated: bool, reference_end: bool, frame: int
    ) -> None:
        if self.outcome != "unfinished":
            raise RuntimeError("cannot record after a terminal transition")
        if self.expected_length is not None:
            if frame != len(self.position):
                raise RuntimeError("evaluated frames must be contiguous from zero")
            if reference_end != (frame == self.expected_length - 1):
                raise RuntimeError("reference_end must identify the actual final frame")
        self.position.append(position)
        self.shaft.append(shaft)
        failed = terminated or not math.isfinite(position) or not math.isfinite(shaft)
        if failed:
            self.outcome = "failed"
        elif reference_end and truncated:
            self.outcome = "completed"
        elif truncated:
            self.outcome = "timeout"
        if self.outcome != "unfinished":
            self.terminal_frame = frame

    def result(self, freeze: FreezeController, reset_applied: bool) -> dict[str, Any]:
        return {
            **asdict(self.case),
            "group": self.case.group,
            "steps": len(self.position),
            "outcome": self.outcome,
            "terminal_frame": self.terminal_frame,
            "position_error_m": error_summary(self.position),
            "shaft_error_rad": error_summary(self.shaft),
            "perturbation": {
                "reset_attempted": int(self.case.group in ("reset", "combined")),
                "reset_applied": int(reset_applied),
                "freeze": freeze.result(),
            },
        }


def suite_summary(cases: tuple[PerturbationCase, ...], results: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {}
    for group in ("nominal", "reset", "freeze", "combined"):
        selected = [c for c in cases if c.group == group]
        rows = [r for r in results if r["group"] == group]
        if selected:
            completed = sum(r["outcome"] == "completed" for r in rows)
            groups[group] = {
                "planned": len(selected),
                "attempted": len(rows),
                "completed": completed,
                "failed": sum(r["outcome"] == "failed" for r in rows),
                "timeout": sum(r["outcome"] == "timeout" for r in rows),
                "unfinished": len(selected) - sum(r["outcome"] != "unfinished" for r in rows),
                "completion_rate": completed / len(selected),
            }
    return {
        "planned_cases": len(cases),
        "attempted_cases": len(results),
        "groups": groups,
        "completion_rate_denominator": "all selected manifest cases (fixed, including unattempted/unfinished)",
        "run_complete": len(results) == len(cases)
        and all(r["outcome"] != "unfinished" and "runner_error_type" not in r for r in results),
    }


def _metadata(manifest_path: Path, checkpoint: Path | None, model_path: Path) -> dict[str, Any]:
    versions = {}
    for package in ("torch", "motrix-env-core", "motrix-env-motrixsim", "motrixsim-core", "wuji-mxlab"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    from wuji_mxlab.tasks.pen_spin import pen_spin_env_cfg as task_cfg
    from wuji_mxlab.tasks.pen_spin.mdp import actions, commands

    implementation = {
        "runner": Path(__file__),
        "task_cfg": Path(task_cfg.__file__),
        "actions": Path(actions.__file__),
        "commands": Path(commands.__file__),
    }
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False)
    return {
        "implementation_sha256": {name: sha256_file(path) for name, path in implementation.items()},
        "source_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
        "model_hash_scope": "root XML only; mesh/include dependencies not covered",
        "manifest_sha256": sha256_file(manifest_path),
        "checkpoint_sha256": sha256_file(checkpoint) if checkpoint else None,
        "model_xml_sha256": sha256_file(model_path),
        "versions": versions,
        "source_revision": git.stdout.strip() if git.returncode == 0 else None,
    }


def evaluate_manifest(
    *,
    checkpoint: Path | None,
    manifest_path: Path,
    output: Path | None = None,
    mode: str = "checkpoint",
    task_config: Path | None = None,
    single_axis: bool = False,
    sim_dt: float = 0.005,
    case_ids: list[str] | None = None,
    clips_root: str | Path | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run each selected case in a fresh single environment, with partial output.

    Integration imports are deliberately lazy: the main CLI imports this module.
    max_steps is a diagnostic cap, never proof of full-clip completion.
    """
    import torch
    from evaluate_pen_spin import EvaluationPenEnv

    from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import pen_evaluation_cfg
    from wuji_mxlab.utils.play_runner import load_actor

    manifest_path = Path(manifest_path)
    cases = load_manifest(manifest_path, clips_root)
    if case_ids is not None:
        requested = set(case_ids)
        if not requested or requested - {c.case_id for c in cases}:
            raise ValueError("unknown/empty case selection")
        cases = tuple(c for c in cases if c.case_id in requested)
    if max_steps is not None:
        _integer(max_steps, "max_steps", 1)
    task, base = pen_evaluation_cfg(single_axis=single_axis)
    if (
        not math.isfinite(sim_dt)
        or sim_dt <= 0
        or not math.isclose(base.ctrl_dt / sim_dt, round(base.ctrl_dt / sim_dt))
    ):
        raise ValueError("sim_dt must be positive and divide control dt")
    result = {
        "protocol": PROTOCOL,
        "metadata": _metadata(manifest_path, checkpoint, Path(base.scene.file)),
        "mode": mode,
        "control_dt": base.ctrl_dt,
        "sim_dt": sim_dt,
        "num_envs": 1,
        "statistics_timing": "post-physics evaluated reference before advance; terminal snapshot before auto-reset",
        "roll_metric_note": "shaft error is invariant to axial roll; roll perturbation tests contact response, not direct roll tracking",
        "cases": [],
    }

    pooled: dict[str, dict[str, list[float]]] = {}

    def write_partial() -> None:
        result.update(suite_summary(cases, result["cases"]))
        for group, values in pooled.items():
            result["groups"][group]["position_error_m"] = error_summary(values["position"])
            result["groups"][group]["shaft_error_rad"] = error_summary(values["shaft"])
        result["pooled_position_error_m"] = error_summary([x for v in pooled.values() for x in v["position"]])
        result["pooled_shaft_error_rad"] = error_summary([x for v in pooled.values() for x in v["shaft"]])
        if output is not None:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Path(output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    write_partial()
    with tempfile.TemporaryDirectory(prefix="pen-robustness-") as temporary:
        recipe = Path(temporary) / "case.json"
        for case in cases:
            stats = CaseStatistics(case)
            freeze = FreezeController(case.freeze_schedule)
            reset_applied = False
            row: dict[str, Any] | None = None
            env = None
            try:
                recipe.write_text(json.dumps({"schema": "wuji_pen_spin_recipe:1", "clips": [case.clip_id]}))
                _, cfg = pen_evaluation_cfg(single_axis=single_axis)
                cfg.sim.dt = sim_dt
                configure_case(cfg, case, recipe, clips_root)
                torch.manual_seed(case.seed)

                class CaseEnv(EvaluationPenEnv):
                    def _post_physics(self, state):
                        # Preserve the actual evaluated frame, before advance.
                        self.case_frame = int(self.command_terms["motion"].time_steps[0])
                        if hasattr(self, "freeze_previous_targets"):
                            action_term = self.action_terms["joint_pos"]
                            frozen = action_term.mask_dofs & action_term.mask_active[:, None]
                            expected = torch.zeros_like(frozen)
                            for event in self.case_freeze.events:
                                if event.start_step <= self.case_frame < event.start_step + event.duration_steps:
                                    for name in event.joint_names:
                                        expected[:, JOINT_NAMES.index(name)] = True
                            if not torch.equal(frozen, expected):
                                raise RuntimeError("actual freeze mask differs from manifest schedule")
                            if not torch.equal(action_term.targets[frozen], self.freeze_previous_targets[frozen]):
                                raise RuntimeError("frozen targets did not retain previous control targets")
                            if bool(frozen.any()):
                                self.case_freeze.verified_frames.append(self.case_frame)
                        super()._post_physics(state)

                    def _update_truncate(self, case_stats=stats):
                        super()._update_truncate()
                        case_stats.record(
                            float(self._evaluated_position[0]),
                            float(self._evaluated_shaft[0]),
                            terminated=bool(self.state.terminated[0]),
                            truncated=bool(self.state.truncated[0]),
                            reference_end=bool(self.state.metrics["reference_end"][0]),
                            frame=self.case_frame,
                        )

                env = CaseEnv(cfg, num_envs=1, seed=case.seed, headless=True)
                state = env.reset()
                motion = env.command_terms["motion"]
                if int(motion.time_steps[0]) != 0 or len(motion.trajectory_starts) != 1:
                    raise RuntimeError("case must initialize its sole clip at frame zero")
                # Read actual simulator pose at initialization; configuration alone
                # is not evidence that reset perturbation reached the simulator.
                from motrix_env_core.math.quaternion import inverse, mul, rotate_vector

                env.evaluation_reads.execute()
                actual_pos = env.evaluation_reads.view("object_pos")[0]
                actual_quat = env.evaluation_reads.view("object_quat")[0]
                reference = motion.object_pose_w[0]
                axis = torch.tensor([1.0, 0.0, 0.0], device=reference.device)
                expected_pos = reference[:3] + rotate_vector(reference[3:], axis * case.axial_slide_m)
                half_roll = math.radians(case.roll_deg) / 2
                roll = reference.new_tensor([math.sin(half_roll), 0.0, 0.0, math.cos(half_roll)])
                expected_quat = mul(reference[3:], roll)
                delta = mul(inverse(expected_quat), actual_quat)
                position_residual = float((actual_pos - expected_pos).norm())
                angle_residual = float(2 * torch.atan2(delta[:3].norm(), delta[3].abs()))
                if (
                    not math.isfinite(position_residual)
                    or not math.isfinite(angle_residual)
                    or position_residual > 1e-5
                    or angle_residual > 1e-4
                ):
                    raise RuntimeError("initial simulator reset snapshot mismatch")
                reset_applied = case.group in ("reset", "combined")
                snapshot_check = {"position_residual_m": position_residual, "orientation_residual_rad": angle_residual}
                action_term = env.action_terms["joint_pos"]
                freeze.clear(action_term)
                actor = load_actor(
                    checkpoint, task_config, state.obs.policy.shape[-1], env.action_space.shape[0], mode, task
                )
                length = int(motion.trajectory_lengths[0])
                stats.expected_length = length
                env.case_freeze = freeze
                budget = length if max_steps is None else min(length, max_steps)
                with torch.inference_mode():
                    for step in range(budget):
                        freeze.before_step(action_term, step)
                        env.freeze_previous_targets = action_term.targets.clone()
                        action = (
                            torch.zeros(1, env.action_space.shape[0]) if actor is None else actor.mean(state.obs.policy)
                        )
                        state = env.step(action)
                        if stats.outcome != "unfinished":
                            break
                row = stats.result(freeze, reset_applied)
                row["failure_reasons"] = env.failure_reasons
                row["initial_snapshot_check"] = snapshot_check
            except BaseException as exc:
                values = pooled.setdefault(case.group, {"position": [], "shaft": []})
                values["position"].extend(stats.position)
                values["shaft"].extend(stats.shaft)
                row = stats.result(freeze, reset_applied)
                # Deliberately omit exception strings: paths/host details are not metadata.
                row["runner_error_type"] = type(exc).__name__
                result["cases"].append(row)
                write_partial()
                raise
            finally:
                if env is not None:
                    freeze.clear(env.action_terms["joint_pos"])
            values = pooled.setdefault(case.group, {"position": [], "shaft": []})
            values["position"].extend(stats.position)
            values["shaft"].extend(stats.shaft)
            result["cases"].append(row)
            write_partial()
    return result
