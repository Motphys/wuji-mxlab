"""Run fixed Wuji Hand 2 cube trials in the upstream MJLab training environment."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
import wuji_mjlab.tasks  # noqa: F401 -- register upstream tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from reorient_scoring import TrialStatistics, control_budget, verify_initial_state
from wuji_mjlab.utils.task_cfg_utils import prepare_task_cfgs

from wuji_mxlab.evaluation_cases import load_cases, quat_error_magnitude

TASK = "WujiHand2_Reorient"


def evaluate(checkpoint: Path, manifest: Path, device: str, seed: int, trace: Path | None = None) -> dict:
    configure_torch_backends()
    cases = load_cases(manifest)
    spec = json.loads(manifest.read_bytes())
    n = cases.num_cases
    cfg, agent = prepare_task_cfgs(TASK, [], play=True)
    if trace is not None:
        from cube_trace import CubeTrace
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        from wuji_mjlab.tasks.reorient.mdp.metrics import finger_collision_frequency, palm_detach_frequency
        from wuji_mjlab.tasks.reorient.mdp.runtime_state import get_fingertip_contact_binding
    cfg.seed = seed
    cfg.scene.num_envs = n
    cfg.auto_reset = False
    cfg.terminations.pop("cage_drop")
    for key in ("reset_robot_pose", "reset_robot_joints", "reset_object_pose"):
        cfg.events.pop(key)
    cmd = cfg.commands["reorient_command"]
    cmd.debug_vis = False
    cmd.goal_switch_delay = 701  # Beyond the fixed 700-step trial.
    root = cfg.scene.entities["robot"].init_state
    torch.testing.assert_close(torch.tensor(root.pos), torch.tensor(spec["root_pos"]))
    torch.testing.assert_close(torch.tensor(root.rot), torch.tensor(spec["root_quat_wxyz"]))
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    try:
        runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(wrapped, asdict(agent), device=device)
        runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
        policy = runner.get_inference_policy(device=device)
        robot, obj = env.scene["robot"], env.scene["object"]
        ids = robot.find_joints(spec["joint_names"], preserve_order=True)[0]
        if list(ids) != list(range(20)):
            raise ValueError("Unexpected hand joint order")
        goal = env.command_manager.get_term("reorient_command")
        origins = env.scene.env_origins
        dt = env.step_dt
        if env.physics_dt not in (0.005, 0.01) or (dt, cmd.success_threshold, cmd.success_hold_steps) != (
            0.02,
            0.2,
            13,
        ):
            raise ValueError("Training task differs from fixed trial protocol")
        budget = control_budget(14.0, dt)
        stats = TrialStatistics(n, cmd.success_threshold, cmd.success_hold_steps, dt)
        with torch.inference_mode():
            wrapped.reset()
            mount = robot.data.default_root_state[:, :7].clone()
            mount[:, :3] += origins
            robot.write_mocap_pose_to_sim(mount, env_ids=torch.arange(n, device=device))
            robot.write_joint_state_to_sim(cases.joint_pos.to(device), cases.joint_vel.to(device))
            poses = cases.object_pose.to(device)
            obj.write_root_link_pose_to_sim(torch.cat((poses[:, :3] + origins, poses[:, [6, 3, 4, 5]]), dim=1))
            obj.write_root_link_velocity_to_sim(torch.cat((cases.object_linvel, cases.object_angvel), dim=1).to(device))
            goal.goal_quat_w.copy_(cases.goal_quat[:, [3, 0, 1, 2]].to(device))
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.sim.sense()
            torch.testing.assert_close(robot.data.root_link_pos_w, mount[:, :3], atol=1e-6, rtol=0)
            torch.testing.assert_close(robot.data.root_link_quat_w, mount[:, 3:], atol=1e-6, rtol=0)
            env.observation_manager.compute(update_history=True)
            obs = wrapped.get_observations()
            measured = {
                "joint_pos": robot.data.joint_pos.cpu(),
                "joint_vel": robot.data.joint_vel.cpu(),
                "object_pose": torch.cat(
                    (obj.data.root_link_pos_w - origins, obj.data.root_link_quat_w[:, [1, 2, 3, 0]]), dim=1
                ).cpu(),
                "object_linvel": obj.data.root_link_lin_vel_w.cpu(),
                "object_angvel": obj.data.root_link_ang_vel_w.cpu(),
                "goal_quat": goal.goal_quat_w[:, [1, 2, 3, 0]].cpu(),
            }
            verification = verify_initial_state(measured, cases)
            if not verification["all_within_1e-5"]:
                raise ValueError(verification["manifest_max_abs_errors"])
            stats.initialize(torch.arange(n), quat_error_magnitude(measured["object_pose"][:, 3:], cases.goal_quat))
            if trace is not None:
                recorder = CubeTrace()
                robot_cfg = SceneEntityCfg("robot", site_names=tuple(f"right_finger{j}_tip" for j in range(1, 6)))
                robot_cfg.resolve(env.scene)
                tip = env.scene["tip_object_contact"]
                binding = get_fingertip_contact_binding(env, robot_cfg, SceneEntityCfg("tip_object_contact"))
                limits = env.sim.model.actuator_forcerange[:, robot.indexing.ctrl_ids, :].abs().amax(-1).expand(n, -1)
            for step in range(1, budget + 1):
                action = policy(obs)
                obs, _, done, _ = wrapped.step(action)
                if trace is not None:
                    recorder.record(
                        action=action,
                        target=env.action_manager.get_term("joint_pos").processed_action,
                        q=obj.data.root_link_quat_w[:, [1, 2, 3, 0]],
                        omega=obj.data.root_link_ang_vel_w,
                        vel=obj.data.root_link_lin_vel_w,
                        torque=robot.data.actuator_force,
                        limits=limits,
                        joint_v=robot.data.joint_vel,
                        contact=binding.contact_mask(tip.data.found > 0),
                        detach=palm_detach_frequency(env),
                        collision=finger_collision_frequency(env),
                    )
                pos = (obj.data.root_link_pos_w - origins).cpu()
                quat = obj.data.root_link_quat_w[:, [1, 2, 3, 0]].cpu()
                bad = ~(
                    torch.isfinite(robot.data.joint_pos).all(1).cpu()
                    & torch.isfinite(pos).all(1)
                    & torch.isfinite(quat).all(1)
                )
                stats.fixed_step(
                    cases, pos, quat, done.bool().cpu(), bad | env.termination_manager.get_term("nan_guard").cpu(), step
                )
                if not stats.active.any():
                    break
                if done.any():
                    env.reset(env_ids=done.nonzero().flatten())  # finished lanes stay excluded
            stats.timeout(step)
            if trace is not None:
                recorder.save(trace)
            result = stats.fixed_result()
            return dict(
                protocol_version="wuji-hand2-common-cases-v1",
                cases_sha256=cases.sha256,
                case_ids=list(cases.case_ids),
                initial_state_verification=verification,
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                task=TASK,
                physics_dt=env.physics_dt,
                control_dt=dt,
                seed=seed,
                num_envs=n,
                timeout_s=14.0,
                control_steps=budget,
                executed_control_steps=step,
                effective_timeout_s=budget * dt,
                min_goal_angle_deg=90.0,
                success_threshold_rad=stats.threshold,
                success_hold_steps=stats.hold_steps,
                goal_sampling="manifest world-frame goals; no resampling",
                statistics_timing="post-forward control endpoint; no retries",
                step_convention="completed control transitions: first endpoint step=1 at t=control_dt",
                error_weighting="finite active lane-transition samples; min includes initial state; nonfinite errors=null",
                **result,
            )
    finally:
        wrapped.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.cases, args.device, args.seed, args.trace)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
