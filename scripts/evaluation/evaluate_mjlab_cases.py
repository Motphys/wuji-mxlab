"""Headless native MuJoCo adapter for wuji-hand2-common-cases-v1 shared trials.

Use the official source checkout on PYTHONPATH; it is never modified. Unlike the
upstream success-rate CLI, every trial resets and no goal is sampled or switched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from wuji_mjlab.tasks.reorient.tooling.scene_builder import SceneMetadata

    from wuji_mxlab.evaluation_cases import EvaluationCases

Array = NDArray[np.float64]
Status = Literal["success", "drop", "timeout", "engine_failure", "numerical_failure"]


@dataclass(frozen=True)
class Protocol:
    name: str = "wuji-hand2-common-cases-v1"
    budget_s: float = 14.0
    ctrl_dt: float = 0.02
    threshold_rad: float = 0.2
    hold_steps: int = 13
    drop_distance_m: float = 0.15


@dataclass(frozen=True)
class PolicyParameters:
    action_scale: float
    ema_alpha: float
    warmup_time_s: float
    history_len: int
    sim_dt: float


@dataclass
class TrialResult:
    case_id: str
    status: Status
    success: bool
    initial_ori_error_rad: float
    min_ori_error_rad: float | None
    final_ori_error_rad: float | None
    elapsed_s: float
    time_to_success_s: float | None
    initial_snapshot: dict[str, list[float]]
    initial_snapshot_sha256: str
    diagnostic: str | None = None


def xyzw_to_wxyz(quat: Array) -> Array:
    return np.asarray(quat, dtype=np.float64)[[3, 0, 1, 2]]


def rotate_vector(quat_wxyz: Array, vector: Array, *, inverse: bool = False) -> Array:
    w = quat_wxyz[0]
    xyz = quat_wxyz[1:] * (-1 if inverse else 1)
    cross = 2 * np.cross(xyz, vector)
    return vector + w * cross + np.cross(xyz, cross)


def classify_step(
    error_rad: float,
    world_z: float,
    initial_z: float,
    hold: int,
    *,
    numerical_failure: bool = False,
    engine_failure: bool = False,
) -> tuple[Status | None, int]:
    """Failure wins over a simultaneous hold; only control ticks count."""
    if engine_failure:
        return "engine_failure", 0
    if numerical_failure or not np.isfinite(error_rad) or not np.isfinite(world_z):
        return "numerical_failure", 0
    if world_z < initial_z - Protocol().drop_distance_m:
        return "drop", 0
    hold = hold + 1 if error_rad < Protocol().threshold_rad else 0
    return ("success" if hold >= Protocol().hold_steps else None), hold


def snapshot_hash(snapshot: dict[str, list[float]]) -> str:
    return hashlib.sha256(
        json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def inject_case(scene: SceneMetadata, cases: EvaluationCases, index: int) -> dict[str, list[float]]:
    import mujoco
    from wuji_mjlab.tasks.reorient.tooling.scene_builder import reset_scene, set_goal_mocap

    reset_scene(scene)
    model, data = scene.model, scene.data
    joint_ids = np.array([model.joint(f"robot/right_finger{f}_joint{j}").id for f in range(1, 6) for j in range(1, 5)])
    dofs = model.jnt_dofadr[joint_ids]
    cube_dof = model.joint("object/cube_freejoint").dofadr[0]
    pose = cases.object_pose[index].numpy().astype(np.float64)
    cube_quat = xyzw_to_wxyz(pose[3:])
    data.qpos[scene.joint_qpos_adr] = cases.joint_pos[index].numpy()
    data.qvel[dofs] = cases.joint_vel[index].numpy()
    adr = scene.cube_qpos_adr
    data.qpos[adr : adr + 3] = pose[:3]
    data.qpos[adr + 3 : adr + 7] = cube_quat
    data.qvel[cube_dof : cube_dof + 3] = cases.object_linvel[index].numpy()
    # MuJoCo freejoint linear velocity is world, angular velocity is body-local.
    data.qvel[cube_dof + 3 : cube_dof + 6] = rotate_vector(cube_quat, cases.object_angvel[index].numpy(), inverse=True)
    data.ctrl[scene.ctrl_ids] = scene.default_joint_pos
    set_goal_mocap(scene, xyzw_to_wxyz(cases.goal_quat[index].numpy()))
    mujoco.mj_forward(model, data)
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, scene.cube_body_id, velocity, 0)
    quat = data.xquat[scene.cube_body_id]
    return {
        "joint_pos": scene.joint_pos.tolist(),
        "joint_vel": data.qvel[dofs].tolist(),
        "object_pose": np.concatenate((data.xpos[scene.cube_body_id], quat[[1, 2, 3, 0]])).tolist(),
        "object_linvel": velocity[3:].tolist(),
        "object_angvel": velocity[:3].tolist(),
        "goal_quat": data.mocap_quat[scene.goal_mocap_id][[1, 2, 3, 0]].tolist(),
        "qpos": data.qpos.tolist(),
        "qvel": data.qvel.tolist(),
        "ctrl": data.ctrl.tolist(),
    }


def evaluate(manifest: Path, onnx: Path, output: Path) -> None:
    import mujoco
    import onnxruntime as ort
    from wuji_mjlab.tasks.reorient.tooling.eval_core import ObsBuilder
    from wuji_mjlab.tasks.reorient.tooling.scene_builder import (
        apply_action,
        build_reorient_scene,
        load_config,
        quat_error_magnitude,
    )

    from wuji_mxlab.evaluation_cases import load_cases

    protocol = Protocol()
    cases = load_cases(manifest)
    payload = json.loads(manifest.read_text())
    sidecar = load_config(onnx.parent)
    params = PolicyParameters(
        float(sidecar.get("action_scale", 0.5)),
        float(sidecar.get("ema_alpha", 0.3)),
        float(sidecar.get("warmup_time_s", 0.4)),
        int(sidecar.get("history_len", 3)),
        float(sidecar.get("sim_dt", 0.01)),
    )
    if params.sim_dt <= 0 or not np.isclose(round(protocol.ctrl_dt / params.sim_dt) * params.sim_dt, protocol.ctrl_dt):
        raise ValueError("sim_dt must divide protocol control period .02 s")
    scene = build_reorient_scene(
        sim_dt=params.sim_dt, ctrl_dt=protocol.ctrl_dt, hand="hand2", hand_side="right", cube_edge_m=0.054
    )
    from wuji_mjlab.tasks.reorient.config.wuji_hand2.hand2_constants import (
        REORIENT_HAND2_ROOT_POS,
        REORIENT_HAND2_ROOT_ROT,
    )

    if not np.allclose(payload["root_pos"], REORIENT_HAND2_ROOT_POS, atol=1e-7, rtol=0):
        raise ValueError("Manifest mount position differs from official Hand2 mount")
    root_quat = np.asarray(payload["root_quat_wxyz"])
    if not np.isclose(abs(np.dot(root_quat, REORIENT_HAND2_ROOT_ROT)), 1.0, atol=1e-6):
        raise ValueError("Manifest mount orientation differs from official Hand2 mount")
    if not np.isclose(scene.model.body_mass[scene.cube_body_id], 0.120, atol=1e-9):
        raise ValueError("Official scene cube mass is not nominal 120 g")
    if payload["cube_edge_m"] != 0.054 or payload["cube_mass_kg"] != 0.120:
        raise ValueError("wuji-hand2-common-cases-v1 requires nominal 54 mm / 120 g cube")
    session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    builder = ObsBuilder(history_length=params.history_len)
    input_name = session.get_inputs()[0].name
    if session.get_inputs()[0].shape[1] != builder.obs_size:
        raise ValueError("ONNX observation size differs from sidecar history length")
    trials: list[TrialResult] = []
    warning_ids = [
        mujoco.mjtWarning.mjWARN_BADQPOS,
        mujoco.mjtWarning.mjWARN_BADQVEL,
        mujoco.mjtWarning.mjWARN_BADQACC,
        mujoco.mjtWarning.mjWARN_BADCTRL,
    ]
    for index, case_id in enumerate(cases.case_ids):
        snapshot = inject_case(scene, cases, index)
        initial_hash = snapshot_hash(snapshot)
        builder.reset()
        # Upstream orientation observation uses WORLD cube * inv(WORLD goal),
        # not tag-local. Only its cube-position observation is tag-local.
        goal = xyzw_to_wxyz(cases.goal_quat[index].numpy())
        initial_error = float(quat_error_magnitude(scene.cube_quat, goal))
        minimum, final = initial_error, initial_error
        previous = scene.default_joint_pos.copy()
        last_action = np.zeros(20, dtype=np.float32)
        status: Status = "timeout"
        hold, elapsed, diagnostic = 0, 0.0, None
        for step in range(round(protocol.budget_s / protocol.ctrl_dt)):
            try:
                obs = builder.build(scene, previous, goal, last_action)
                if not np.isfinite(obs).all():
                    status, diagnostic = "numerical_failure", "Non-finite policy observation"
                    break
                action = session.run(None, {input_name: obs.reshape(1, -1)})[0][0]
                if action.shape != (20,):
                    raise ValueError(f"Expected 20 policy actions, received {action.shape}")
                if not np.isfinite(action).all():
                    status, diagnostic = "numerical_failure", "Non-finite policy action"
                    break
                previous = apply_action(
                    scene,
                    action,
                    previous,
                    step,
                    action_scale=params.action_scale,
                    ema_alpha=params.ema_alpha,
                    warmup_time_s=params.warmup_time_s,
                )
                last_action = action.copy()
                numerical = False
                # Check every substep: MuJoCo can auto-reset after BADQ* warnings.
                for _ in range(scene.n_substeps):
                    mujoco.mj_step(scene.model, scene.data)
                    elapsed += params.sim_dt
                    numerical = (
                        not np.isfinite(scene.data.qpos).all()
                        or not np.isfinite(scene.data.qvel).all()
                        or not np.isfinite(scene.data.qacc).all()
                        or any(scene.data.warning[w].number for w in warning_ids)
                    )
                    if numerical:
                        break
                final = float(quat_error_magnitude(scene.cube_quat, goal))
                if np.isfinite(final):
                    minimum = min(minimum, final)
                decision, hold = classify_step(
                    final, float(scene.cube_pos[2]), snapshot["object_pose"][2], hold, numerical_failure=numerical
                )
                if decision is not None:
                    status = decision
                    break
            except mujoco.FatalError as error:
                status, diagnostic = "engine_failure", str(error)
                break
        trials.append(
            TrialResult(
                case_id,
                status,
                status == "success",
                initial_error,
                minimum,
                final if np.isfinite(final) else None,
                elapsed,
                elapsed if status == "success" else None,
                snapshot,
                initial_hash,
                diagnostic,
            )
        )
    report = {
        "protocol": asdict(protocol),
        "backend": "native-mujoco",
        "manifest": str(manifest.resolve()),
        "manifest_sha256": cases.sha256,
        "onnx": str(onnx.resolve()),
        "onnx_sha256": hashlib.sha256(onnx.read_bytes()).hexdigest(),
        "policy_parameters": asdict(params),
        "policy_sidecar": sidecar,
        "mount": {"root_pos": list(REORIENT_HAND2_ROOT_POS), "root_quat_wxyz": list(REORIENT_HAND2_ROOT_ROT)},
        "num_cases": len(trials),
        "success_rate": sum(t.success for t in trials) / len(trials),
        "status_counts": {
            s: sum(t.status == s for t in trials)
            for s in ("success", "drop", "timeout", "engine_failure", "numerical_failure")
        },
        "trials": [asdict(t) for t in trials],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.manifest, args.onnx, args.output)


if __name__ == "__main__":
    main()
