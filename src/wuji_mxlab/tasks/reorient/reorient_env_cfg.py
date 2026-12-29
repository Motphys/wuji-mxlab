"""Hand 2 reorientation: scene, randomization and manager configuration at 50 Hz."""

import copy
import json
from itertools import combinations
from pathlib import Path

import torch
from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.scene.sensor import ActuatorForceSensorCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.manager.env import ManagerBasedEnvCfg, ManagerEnv
from motrix_env_core.manager.events import EventCfg, FuncEventCfg
from motrix_env_core.manager.metrics import FuncMetricCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.manager.terminations import FuncTerminationCfg, time_out
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomPairSelector, GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import (
    ASSET_DIR,
    HAND_CAPSULE_GEOMS,
    HAND_COVER_GEOMS,
    HAND_PAD_GEOMS,
    JOINT_NAMES,
    LINK_NAMES,
    load_hand_model,
)
from wuji_mxlab.tasks.reorient.mdp import metrics as met
from wuji_mxlab.tasks.reorient.mdp import rewards as rew
from wuji_mxlab.tasks.reorient.mdp.actions import JointPositionOffsetEMAActionCfg
from wuji_mxlab.tasks.reorient.mdp.cage import CageStateCfg, reset_cage, update_cage
from wuji_mxlab.tasks.reorient.mdp.commands import InHandReorientCommandCfg
from wuji_mxlab.tasks.reorient.mdp.curriculums import DisturbanceCfg, update_disturbance_curriculum
from wuji_mxlab.tasks.reorient.mdp.events import (
    apply_object_disturbance,
    reset_cube,
    reset_disturbance,
    reset_hand,
    reset_mount,
    update_reference_cube,
)
from wuji_mxlab.tasks.reorient.mdp.randomization import (
    DynamicsScalesCfg,
    FixedPhysicsCfg,
    PrincipalFrameQuery,
    SurfaceScalesCfg,
    jitter_surface_poses,
    write_dynamics,
    write_fixed_physics,
    write_surfaces,
)
from wuji_mxlab.tasks.reorient.mdp.terminations import cage_drop, nonfinite_state
from wuji_mxlab.tasks.reorient.reorient_terms import policy_group, value_group
from wuji_mxlab.tasks.reorient.sensors import (
    DISTAL_GEOMS,
    GEOMS,
    PALM_GEOMS,
    TIP_GEOMS,
    Hand2ContactSensorsCfg,
    build_contact_sensors,
    contact_found,
)
from wuji_mxlab.visualization import STUDIO, configure_playback


@configclass
class ReorientEnvCfg(ManagerBasedEnvCfg):
    def event_cfgs(self) -> dict[str, EventCfg]:
        events = super().event_cfgs()
        if Path(self.scene.file) in (STUDIO / "reorient.xml", STUDIO / "original_reorient.xml"):
            marker = BodySelector(entity=None, names=("reference_cube",)).write
            for mode in ("step", "sim_reset"):
                events[f"reference_cube_{mode}"] = FuncEventCfg(
                    mode=mode,
                    func=update_reference_cube,
                    params={"rotation": marker.kinematic_quaternion},
                )
        return events

    def for_play(self) -> "ReorientEnvCfg":
        cfg = self.for_evaluation()
        configure_playback(cfg)
        return cfg

    def for_evaluation(self) -> "ReorientEnvCfg":
        cfg = copy.deepcopy(self)
        cfg.observations["policy"] = policy_group(corruption=False)
        # Keep absolute startup writes for the calibrated hand, cube COM and geometry.
        physics = cfg.shared["physics"]
        physics.kp_log_uniform_scale = physics.damping_log_uniform_scale = (1.0, 1.0)
        physics.sliding_friction_uniform_scale = physics.mass_uniform_scale = (1.0, 1.0)
        physics.com_uniform_offset = (0.0, 0.0)
        physics.size_scale_ranges = ((1.0, 1.0),) * len(physics.size_scale_ranges)
        for name in ("dynamics", "surfaces"):
            cfg.events.pop(name, None)
            cfg.shared.pop(name, None)
        cfg.events.pop("surface_jitter", None)
        cfg.events.pop("mount", None)
        cfg.actions["joint_pos"].encoder_bias_range = (0.0, 0.0)
        cfg.events.pop("disturbance_curriculum", None)
        cfg.events.pop("object_disturbance", None)
        return cfg


@registry.envcfg("wuji-hand2-reorient")
def make_reorient_cfg() -> ReorientEnvCfg:
    damping_ramp = (0.05, 0.25)
    hand = load_hand_model()
    data = json.loads((ASSET_DIR / "metadata.json").read_text())
    size_geoms = ("cube",) + HAND_CAPSULE_GEOMS
    sized = GeomSelector(entity=None, names=size_geoms)
    joints = JointSelector(entity=None, names=JOINT_NAMES)
    cube = LinkSelector(entity=None, names="cube")
    palm = LinkSelector(entity=None, names="right_palm_link")
    mount = BodySelector(entity=None, names="right_mount")
    cube_body = BodySelector(entity=None, names=("cube",))
    actuators = ActuatorSelector(entity=None, names=hand.actuator_names)
    # Fixed mount and palm links cannot take dynamic inertia overrides.
    hand_links = tuple(n for n in data["body_names"] if n.startswith("right_finger"))
    links = LinkSelector(entity=None, names=hand_links + ("cube",))
    surface_names = HAND_COVER_GEOMS + HAND_PAD_GEOMS
    surfaces = GeomSelector(entity=None, names=surface_names)
    gains = data["reorient_constants"]["HAND2_REORIENT_ACTUATOR_GAINS"]
    physics = FixedPhysicsCfg(
        actuator_names=hand.actuator_names,
        nominal_kp=tuple(gains[j][0] for j in hand.joint_names),
        nominal_damping=tuple(gains[j][1] for j in hand.joint_names),
        geom_names=GEOMS,
        nominal_friction=((0.7, 0.005, 0.0001),) * len(GEOMS),
        kp_log_uniform_scale=(0.75, 1.5),
        damping_log_uniform_scale=(0.5, 2.0),
        sliding_friction_uniform_scale=(0.55, 1.45),
        com_uniform_offset=(-0.003, 0.003),
        size_geoms=size_geoms,
        size_scale_ranges=((0.85, 1.15), (0.97, 1.03)),
        size_group_ids=(0,) + (1,) * len(HAND_CAPSULE_GEOMS),
    )
    # Abduction joints have no initial offset; the other joints flex before clamping.
    offsets = torch.tensor([(0.0, 0.0) if name.endswith("_joint2") else (-0.3, -0.1) for name in hand.joint_names])
    effort = SensorSelector(names=tuple(f"force_{name}_actuator" for name in JOINT_NAMES)).values
    tip_contacts = contact_found(TIP_GEOMS)
    self_contacts = GeomPairSelector(pairs=tuple(combinations(GEOMS, 2))).colliding
    grasp_contacts = {
        "distal_contact_found": contact_found(DISTAL_GEOMS),
        "palm_contact_found": contact_found(PALM_GEOMS),
    }
    cfg = ReorientEnvCfg(
        scene=SceneCfg(
            file=str(ASSET_DIR / "hand2/mjcf/reorient.xml"),
            sensors=Hand2ContactSensorsCfg(
                contacts={
                    **dict(build_contact_sensors(data)),
                    **{f"force_{name}": ActuatorForceSensorCfg(actuator=name) for name in hand.actuator_names},
                }
            ),
        ),
        sim=SimCfg(dt=0.01),
        ctrl_dt=0.02,
        max_episode_seconds=50.0,
        shared={
            "cage": CageStateCfg(),
            "start_velocity": met.VelocitySnapshotCfg(),
            "physics": physics,
            "disturbance": DisturbanceCfg(),
            "dynamics": DynamicsScalesCfg(
                hand_count=len(hand_links),
                joint_count=len(hand.joint_names),
                hand_mass_uniform_scale=(0.4, 1.5),
                cube_mass_uniform_scale=(0.4, 1.6),
                armature_uniform_scale=(0.75, 1.3),
                seed_offset=42601,
            ),
            "surfaces": SurfaceScalesCfg(
                group_ids=(0,) * len(HAND_COVER_GEOMS) + (1,) * len(HAND_PAD_GEOMS),
                # Per group: time constant, damping ratio, width, minimum impedance.
                lower=((1.0, 0.8, 2.0, 0.5), (1.0, 0.8, 1.0, 0.5)),
                upper=((2.0, 1.2, 5.0, 1.0), (2.0, 1.2, 2.0, 1.0)),
                seed_offset=42602,
            ),
        },
        commands={"reorient": InHandReorientCommandCfg()},
        metrics={
            "action_delta_rms": FuncMetricCfg(func=met.action_delta_rms),
            "action_jerk_rms": FuncMetricCfg(func=met.action_jerk_rms),
            "target_delta_abs_mean": FuncMetricCfg(func=met.target_delta_abs_mean),
            "cage_escape_frequency": FuncMetricCfg(func=met.cage_escape_frequency),
            "fingertip_contact_count": FuncMetricCfg(
                func=met.fingertip_contact_count, params={"tip_contact_found": tip_contacts}
            ),
            "torque_saturation_ratio": FuncMetricCfg(
                func=met.torque_saturation_ratio,
                params={"actuator_force": effort, "force_range": actuators.force_range},
            ),
            "joint_vel_rms": FuncMetricCfg(func=met.joint_vel_rms, params={"velocity": joints.velocity}),
            "joint_acceleration_fd_rms": FuncMetricCfg(
                func=met.joint_acceleration_fd_rms, params={"velocity": joints.velocity}
            ),
            "cube_height_above_palm": FuncMetricCfg(
                func=met.cube_height_above_palm,
                params={"palm_pos": palm.position, "palm_quat": palm.quaternion, "object_pos": cube.position},
            ),
            "finger_collision_frequency": FuncMetricCfg(
                func=met.finger_collision_frequency, params={"finger_self_pairs": self_contacts}
            ),
            "palm_detach_frequency": FuncMetricCfg(func=rew.palm_detach_reward, params=grasp_contacts.copy()),
            "reorient/orientation_error": FuncMetricCfg(func=met.orientation_error),
            "reorient/success_event": FuncMetricCfg(func=met.success_event, reduce="sum"),
            "reorient/cube_survival_steps": FuncMetricCfg(func=met.cube_survival_steps, reduce="last"),
            "reorient/success_interval_sum": FuncMetricCfg(func=met.success_interval_sum, reduce="last"),
            # Every reached goal contributes exactly one successful interval.
            "reorient/success_interval_count": FuncMetricCfg(func=met.goal_reach_count, reduce="last"),
            "reorient/goal_reach_count": FuncMetricCfg(func=met.goal_reach_count, reduce="last"),
            "reorient/terminated_transition": FuncMetricCfg(func=met.terminated_transition, reduce="sum"),
        },
        actions={
            "joint_pos": JointPositionOffsetEMAActionCfg(
                actuators=actuators,
                history_length=3,
                encoder_bias_range=(-0.01, 0.01),
                default_joint_pos=hand.default_joint_pos,
                lower_limits=hand.lower_limits,
                upper_limits=hand.upper_limits,
            )
        },
        events={
            "snapshot_velocity": FuncEventCfg(
                mode="step", func=met.snapshot_velocity, params={"velocity": joints.velocity}
            ),
            "reset_cage": FuncEventCfg(mode="sim_reset", func=reset_cage),
            "update_cage": FuncEventCfg(
                mode="post_physics",
                func=update_cage,
                params={
                    "palm_pos": palm.position,
                    "palm_quat": palm.quaternion,
                    "hand_pos": LinkSelector(entity=None, names=LINK_NAMES).position,
                    "object_pos": cube.position,
                },
            ),
            "disturbance_curriculum": FuncEventCfg(
                mode="episode_reset",
                func=update_disturbance_curriculum,
                params={"survival_increment": 0.1, "early_drop_penalty": 0.2},
            ),
            "reset_disturbance": FuncEventCfg(mode="sim_reset", func=reset_disturbance),
            "object_disturbance": FuncEventCfg(
                mode="interval",
                interval_range_s=(0.6, 1.8),
                func=apply_object_disturbance,
                params={
                    "warmup_time_s": 3.0,
                    "min_speed": 0.05,
                    "max_speed": 0.15,
                    "velocity": cube_body.write.linear_velocity,
                    "object_linvel": cube.linear_velocity,
                },
            ),
            "dynamics": FuncEventCfg(
                mode="startup",
                func=write_dynamics,
                params={
                    "mass": links.write.mass,
                    "moments": links.write.principal_moments,
                    "axes": links.write.principal_axes,
                    "inertia_scale_range": (0.4, 1.5),
                    "armature": joints.write.armature,
                    "nominal_mass": links.default_mass,
                    "nominal_frame": PrincipalFrameQuery(links.default_inertia),
                    "nominal_armature": joints.default_armature,
                },
            ),
            "surfaces": FuncEventCfg(
                mode="startup",
                func=write_surfaces,
                params={
                    "response": surfaces.write.contact_response,
                    "nominal_response": surfaces.default_contact_response,
                    "impedance": surfaces.write.contact_impedance,
                    "nominal_impedance": surfaces.default_contact_impedance,
                },
            ),
            "surface_jitter": FuncEventCfg(
                mode="sim_reset",
                func=jitter_surface_poses,
                params={
                    "poses": surfaces.write.pose,
                    "nominal_pose": surfaces.default_local_pose,
                    "max_offset": 0.0005,
                },
            ),
            "mount": FuncEventCfg(
                mode="sim_reset",
                func=reset_mount,
                params={
                    "nominal": mount.default_quaternion,
                    "pitch_range": (-0.4, 0.1),
                    "rotation": mount.write.kinematic_quaternion,
                },
            ),
            "hand": FuncEventCfg(
                mode="sim_reset",
                func=reset_hand,
                params={
                    "default": torch.tensor(hand.default_joint_pos, dtype=torch.float32),
                    "lower": torch.tensor(hand.lower_limits, dtype=torch.float32),
                    "upper": torch.tensor(hand.upper_limits, dtype=torch.float32),
                    "offset_lower": offsets[:, 0],
                    "offset_upper": offsets[:, 1],
                    "sim_writes": {"position": joints.write.position, "velocity": joints.write.velocity},
                },
            ),
            "cube": FuncEventCfg(
                mode="sim_reset",
                func=reset_cube,
                params={
                    "spawn": torch.tensor(data["cube_initial_pos"], dtype=torch.float32),
                    "position_noise": 0.01,
                    "sim_writes": {
                        "position": cube_body.write.position,
                        "rotation": cube_body.write.quaternion,
                        "linear_velocity": cube_body.write.linear_velocity,
                        "angular_velocity": cube_body.write.angular_velocity,
                    },
                },
            ),
            "physics": FuncEventCfg(
                mode="startup",
                func=write_fixed_physics,
                params={
                    "nominal_sizes": sized.default_size,
                    "sim_writes": {
                        "com": LinkSelector(entity=None, names=(physics.com_link,)).write.center_of_mass,
                        "kp": actuators.write.kp,
                        "damping": actuators.write.damping,
                        "friction": GeomSelector(entity=None, names=physics.geom_names).write.friction,
                        "geom_sizes": sized.write.size,
                    },
                },
            ),
        },
        observations={"policy": policy_group(), "value": value_group(physics)},
        rewards={
            "cage_escape": FuncRewardCfg(func=rew.cage_penalty, params={}, weight=-500.0),
            "orientation": FuncRewardCfg(
                func=rew.orientation_alignment,
                params={
                    "bound": 0.2,
                    "margin": 3.14159,
                    "object_quat": cube.quaternion,
                },
                weight=15.0,
            ),
            "hand_pose": FuncRewardCfg(
                func=rew.hand_pose_penalty,
                params={"joint_pos": joints.position},
                weight=-0.2,
            ),
            "torque": FuncRewardCfg(
                func=rew.torque_penalty,
                params={"actuator_force": effort},
                weight=-24.0,
            ),
            "action_rate": FuncRewardCfg(func=rew.action_rate_combined, weight=-0.05),
            "action_hf": rew.TargetDifferencePenaltyCfg(order=2, ramp_fractions=damping_ramp, weight=-30.0),
            "target_rate": rew.TargetDifferencePenaltyCfg(order=1, ramp_fractions=damping_ramp, weight=-25.0),
            "action_sat_hinge": FuncRewardCfg(
                func=rew.action_sat_hinge, params={"threshold": 0.9, "max_excess": 2.0}, weight=-6.0
            ),
            "hold": FuncRewardCfg(func=rew.hold_escalation, params={}, weight=4.694),
            "tip_slide": FuncRewardCfg(
                func=rew.tip_slide_penalty,
                params={
                    "threshold": 0.0,
                    "object_linvel": cube.linear_velocity,
                    "tip_contact_found": tip_contacts,
                    "tip_site_linvel": SensorSelector(
                        names=tuple(f"reorient_velocity_right_finger{f}_tip" for f in range(1, 6))
                    ).values,
                },
                weight=-0.3,
            ),
            "palm_detach": FuncRewardCfg(
                func=rew.palm_detach_reward,
                params=grasp_contacts,
                weight=0.5,
            ),
            "finger_collision": FuncRewardCfg(
                func=rew.finger_self_collision_penalty,
                params={
                    "pair_indices": rew.finger_self_collision_indices(),
                    "finger_self_pairs": self_contacts,
                },
                weight=-1.0,
            ),
        },
        terminations={
            "time_out": FuncTerminationCfg(func=time_out, time_out=True),
            "cage_drop": FuncTerminationCfg(func=cage_drop),
            "nonfinite": FuncTerminationCfg(
                func=nonfinite_state,
                params={
                    "joint_pos": joints.position,
                    "object_pos": cube.position,
                    "object_quat": cube.quaternion,
                },
            ),
        },
    )

    return cfg


# Register the runtime only after its configuration factory.
registry.env("wuji-hand2-reorient")(ManagerEnv)
