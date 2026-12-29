"""Fixed-wrist Hand2 pen tracking task, 50 Hz."""

import copy
import json
import math
from pathlib import Path

import torch
from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.scene.sensor import ActuatorForceSensorCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.manager.env import ManagerBasedEnvCfg, ManagerEnv
from motrix_env_core.manager.events import EventCfg, FuncEventCfg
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
)
from wuji_mxlab.tasks.pen_spin.mdp.actions import SingleHandResidualEMAActionCfg
from wuji_mxlab.tasks.pen_spin.mdp.commands import SingleHandTrackingCommandCfg
from wuji_mxlab.tasks.pen_spin.mdp.curriculums import DisturbanceScheduleCfg
from wuji_mxlab.tasks.pen_spin.mdp.events import (
    FingertipDisturbanceCfg,
    PenDisturbanceCfg,
    reset_offsets,
    reset_to_reference_state,
    update_reference_pen,
)
from wuji_mxlab.tasks.pen_spin.mdp.randomization import (
    PEN_GEOMS,
    CapsuleScaleCfg,
    ContactScalesCfg,
    EncoderBiasCfg,
    PenPhysicsCfg,
    write_fixed_inertial,
    write_hand_capsule_sizes,
    write_joint_parameters,
    write_pen_contact_params,
    write_pen_dimensions,
    write_pen_physics,
)
from wuji_mxlab.tasks.pen_spin.mdp.rewards import (
    SustainedOvercurrentCfg,
    action_rate_combined,
    finger_self_collision_penalty,
    joint_position_tracking_reward,
    link_position_tracking_reward,
    normalized_joint_torques_l2,
    object_axis_point_tracking_reward,
    object_position_tracking_reward,
    pen_self_collision_indices,
)
from wuji_mxlab.tasks.pen_spin.mdp.terminations import (
    object_position_error_exceeded,
    object_shaft_direction_error_exceeded,
    reference_end,
)
from wuji_mxlab.tasks.pen_spin.pen_spin_terms import pen_diagnostics_cfg, pen_observations
from wuji_mxlab.tasks.pen_spin.sensors import (
    ACTUATOR_NAMES,
    FORCE_SENSOR_NAMES,
    PEN_CONTACT_GEOMS,
    SELF_CONTACT_PAIRS,
    PenEffortSensorsCfg,
)
from wuji_mxlab.tasks.pen_spin.tooling.clip_store import DATA_ROOT
from wuji_mxlab.visualization import STUDIO, configure_playback


@configclass
class PenEnvCfg(ManagerBasedEnvCfg):
    def event_cfgs(self) -> dict[str, EventCfg]:
        events = super().event_cfgs()
        if Path(self.scene.file) in (STUDIO / "pen_spin.xml", STUDIO / "original_pen_spin.xml"):
            marker = BodySelector(entity=None, names=("reference_pen",)).write
            for mode in ("step", "sim_reset"):
                events[f"reference_pen_{mode}"] = FuncEventCfg(
                    mode=mode,
                    func=update_reference_pen,
                    params={"position": marker.kinematic_position, "rotation": marker.kinematic_quaternion},
                )
        return events

    def for_play(self) -> "PenEnvCfg":
        cfg = self.for_evaluation()
        configure_playback(cfg)
        return cfg

    def for_evaluation(self) -> "PenEnvCfg":
        cfg = copy.deepcopy(self)
        cfg.commands["motion"].trajectory_sampling_mode = "uniform"
        cfg.commands["motion"].first_frame_hold_prob = 1.0
        cfg.commands["motion"].first_frame_hold_s = (1.0, 1.0)
        cfg.events.pop("pen_disturbance", None)
        cfg.events.pop("fingertip_disturbance", None)
        # Native reset restores nominal contact and capsule parameters without overrides.
        for name in ("contact_params_cover", "contact_params_pad", "robot_geom_size"):
            cfg.events.pop(name, None)
            cfg.shared.pop(name, None)
        # Reapply calibrated gains, effort limits, hardware geometry and coupled inertia.
        physics = cfg.shared["pen_physics"]
        physics.kp_log_uniform_scale = physics.damping_log_uniform_scale = (1.0, 1.0)
        physics.sliding_log_uniform = (physics.nominal_friction[0],) * 2
        physics.torsion_log_uniform_scale = (1.0, 1.0)
        physics.com_uniform_half_width = (0.0, 0.0, 0.0)
        physics.armature_log_uniform_scale = (1.0, 1.0)
        physics.effort_uniform_scale = (1.0, 1.0)
        physics.radius_range_m = (0.0149 / 2,) * 2
        physics.length_range_m = (0.250,) * 2
        physics.mass_alpha_range = physics.hand_alpha_range = physics.hand_stretch_range = (0.0, 0.0)
        cfg.events["reference"].params["offsets"] = reset_offsets(None, None)
        cfg.actions["joint_pos"].mask_prob = 0.0
        cfg.shared["encoder_bias"].bias_range = (0.0, 0.0)
        policy = cfg.observations["policy"]
        policy.enable_corruption = False
        policy.terms["object_pose"] = copy.deepcopy(cfg.observations["value"].terms["object_pose"])
        policy.terms["object_pose"].history_length = 3
        return cfg


def contact_event(geom_names: tuple[str, ...], scale_key: str) -> FuncEventCfg:
    if not geom_names or len(geom_names) != len(set(geom_names)):
        raise ValueError("contact randomization requires nonempty unique geom names")
    geoms = GeomSelector(entity=None, names=geom_names)
    return FuncEventCfg(
        mode="startup",
        func=write_pen_contact_params,
        params={
            "scale_key": scale_key,
            "response": geoms.write.contact_response,
            "impedance": geoms.write.contact_impedance,
            "nominal_response": geoms.default_contact_response,
            "nominal_impedance": geoms.default_contact_impedance,
        },
    )


PEN_TASK = "wuji-hand2-pen-spin"
SINGLE_AXIS_TASK = "wuji-hand2-pen-spin-single-axis"


@registry.envcfg(PEN_TASK)
def make_pen_cfg() -> PenEnvCfg:
    metadata = json.loads((ASSET_DIR / "metadata.json").read_text())
    limits = metadata["joint_limits"]
    joints = JointSelector(entity=None, names=JOINT_NAMES)
    pen_body = BodySelector(entity=None, names=("cube",))
    pen = LinkSelector(entity=None, names="cube")
    tips = LinkSelector(entity=None, names=tuple(f"right_finger{i}_link4" for i in range(1, 6)))
    palm = LinkSelector(entity=None, names="right_palm_link")
    links = LinkSelector(entity=None, names=LINK_NAMES)
    forces = SensorSelector(names=FORCE_SENSOR_NAMES)
    calibration = metadata["pen_spin"]["calibration"]
    if tuple(row["joint"] for row in calibration) != JOINT_NAMES:
        raise ValueError("pen calibration must follow the reference joint order")
    actuators = ActuatorSelector(entity=None, names=ACTUATOR_NAMES)
    pen_link = LinkSelector(entity=None, names=("cube",))
    capsules = GeomSelector(entity=None, names=HAND_CAPSULE_GEOMS)
    pen_geoms = GeomSelector(entity=None, names=PEN_GEOMS)
    hand = LinkSelector(entity=None, names=LINK_NAMES[1:])  # Fixed palm has no dynamic inertia.
    return PenEnvCfg(
        scene=SceneCfg(
            file=str(ASSET_DIR / "hand2/mjcf/pen_spin.xml"),
            sensors=PenEffortSensorsCfg(
                forces={
                    sensor: ActuatorForceSensorCfg(actuator=actuator)
                    for sensor, actuator in zip(FORCE_SENSOR_NAMES, ACTUATOR_NAMES, strict=True)
                }
            ),
        ),
        sim=SimCfg(dt=0.01),
        ctrl_dt=0.02,
        max_episode_seconds=60.0,
        shared={
            "disturbance_schedule": DisturbanceScheduleCfg(),
            "encoder_bias": EncoderBiasCfg(bias_range=(-0.01, 0.01)),
            "pen_physics": PenPhysicsCfg(
                nominal_kp=tuple(float(row["kp"]) for row in calibration),
                nominal_damping=tuple(float(row["kv"]) for row in calibration),
                nominal_friction=(0.7, 0.005, 0.0001),
                nominal_com=(0.0, 0.0, 0.0),
                kp_log_uniform_scale=(0.9, 1.1),
                damping_log_uniform_scale=(0.8, 1.1),
                sliding_log_uniform=(0.35, 1.4),
                torsion_log_uniform_scale=(0.5, 2.0),
                com_uniform_half_width=(0.04, 0.0005, 0.0005),
                armature_log_uniform_scale=(0.5, 2.0),
                effort_uniform_scale=(0.7, 1.0),
                radius_range_m=(0.014 / 2, 0.016 / 2),
                length_range_m=(0.205, 0.265),
                mass_alpha_range=(0.5 * math.log(0.4), 0.5 * math.log(1.6)),
                hand_alpha_range=(-0.458, 0.203),
                hand_stretch_range=(-0.2, 0.2),
                calibration_seed_offset=5260622,
                joint_seed_offset=5260623,
                dimensions_seed_offset=5260627,
                mass_seed_offset=5260624,
                hand_seed_offset=5260625,
            ),
            "contact_params_cover": ContactScalesCfg(
                time_constant=(1.0, 2.0),
                damping_ratio=(0.467, 1.333),
                width=(2.0, 6.78),
                min_impedance=(0.3, 1.0),
                seed_offset=5260626,
            ),
            "contact_params_pad": ContactScalesCfg(
                time_constant=(1.0, 2.0),
                damping_ratio=(0.467, 1.333),
                width=(1.0, 2.62),
                min_impedance=(0.3, 1.0),
                seed_offset=5260628,
            ),
            "robot_geom_size": CapsuleScaleCfg(uniform_scale=(0.97, 1.03), seed_offset=5260629),
        },
        commands={
            "motion": SingleHandTrackingCommandCfg(
                recipe_path=str(DATA_ROOT / "recipe/03_continuous_multi_axis.json"),
                trajectory_sampling_mode="adaptive",
                adaptive_sampling_kernel_size=5,
            ),
        },
        metrics=pen_diagnostics_cfg(),
        actions={"joint_pos": SingleHandResidualEMAActionCfg(actuators=actuators)},
        events={
            "pen_disturbance": PenDisturbanceCfg(pen=pen),
            # Max geom_rbound per link4 from the reference Hand2 pen model, in metres.
            "fingertip_disturbance": FingertipDisturbanceCfg(
                tips=tips, tip_radii=(0.02595776, 0.02346529, 0.02346529, 0.02346529, 0.02346529)
            ),
            "reference": FuncEventCfg(
                mode="sim_reset",
                func=reset_to_reference_state,
                params={
                    "offsets": reset_offsets(),
                    "writes": {
                        "joint_position": joints.write.position,
                        "joint_velocity": joints.write.velocity,
                        "position": pen_body.write.position,
                        "rotation": pen_body.write.quaternion,
                        "linear_velocity": pen_body.write.linear_velocity,
                        "angular_velocity": pen_body.write.angular_velocity,
                    },
                },
            ),
            "physics": FuncEventCfg(
                mode="startup",
                func=write_pen_physics,
                params={
                    "writes": {
                        "kp": actuators.write.kp,
                        "damping": actuators.write.damping,
                        "friction": GeomSelector(entity=None, names=PEN_CONTACT_GEOMS).write.friction,
                        "com": pen_link.write.center_of_mass,
                    }
                },
            ),
            "joint_parameters": FuncEventCfg(
                mode="startup",
                func=write_joint_parameters,
                params={
                    "nominal_armature": joints.default_armature,
                    "nominal_effort": actuators.default_force_range,
                    "writes": {
                        "armature": joints.write.armature,
                        "effort": actuators.write.force_range,
                    },
                },
            ),
            "contact_params_cover": contact_event(HAND_COVER_GEOMS, "contact_params_cover"),
            "contact_params_pad": contact_event(HAND_PAD_GEOMS, "contact_params_pad"),
            "robot_geom_size": FuncEventCfg(
                mode="startup",
                func=write_hand_capsule_sizes,
                params={
                    "nominal": capsules.default_size,
                    "sizes": capsules.write.size,
                },
            ),
            "pen_dimensions": FuncEventCfg(
                mode="startup",
                func=write_pen_dimensions,
                params={
                    "nominal_sizes": pen_geoms.default_size,
                    "nominal_poses": pen_geoms.default_local_pose,
                    "nominal_mass": pen_link.default_mass,
                    "writes": {
                        "sizes": pen_geoms.write.size,
                        "poses": pen_geoms.write.pose,
                        "mass": pen_link.write.mass,
                        "moments": pen_link.write.principal_moments,
                        "axes": pen_link.write.principal_axes,
                    },
                },
            ),
            "robot_inertial": FuncEventCfg(
                mode="startup",
                func=write_fixed_inertial,
                params={
                    "nominal_mass": hand.default_mass,
                    "nominal_com": hand.default_center_of_mass,
                    "nominal_inertia": hand.default_inertia,
                    "sim_writes": {
                        "mass": hand.write.mass,
                        "moments": hand.write.principal_moments,
                        "axes": hand.write.principal_axes,
                        "com": hand.write.center_of_mass,
                    },
                },
            ),
        },
        observations=pen_observations(joints, pen, palm, links),
        rewards={
            "object_pos": FuncRewardCfg(
                func=object_position_tracking_reward,
                params={
                    "sigma": 0.05,
                    "object_pos": pen.position,
                    "palm_pos": palm.position,
                    "palm_quat": palm.quaternion,
                },
                weight=2.0,
            ),
            "object_axis": FuncRewardCfg(
                func=object_axis_point_tracking_reward,
                params={
                    "sigma": 0.04,
                    "object_pos": pen.position,
                    "object_quat": pen.quaternion,
                    "palm_pos": palm.position,
                    "palm_quat": palm.quaternion,
                },
                weight=8.0,
            ),
            "link_pos": FuncRewardCfg(
                func=link_position_tracking_reward,
                params={
                    "sigma": 0.025,
                    "link_pos": links.position,
                    "palm_pos": palm.position,
                    "palm_quat": palm.quaternion,
                },
                weight=1.0,
            ),
            "joint_pos": FuncRewardCfg(
                func=joint_position_tracking_reward,
                params={
                    "sigma": 0.1,
                    "joint_range": torch.tensor([hi - lo for lo, hi in limits], dtype=torch.float32).clamp_min(1e-06),
                    "joint_pos": joints.position,
                },
                weight=1.0,
            ),
            "action_rate": FuncRewardCfg(func=action_rate_combined, weight=-0.1),
            "finger_collision": FuncRewardCfg(
                func=finger_self_collision_penalty,
                params={
                    "pair_indices": pen_self_collision_indices(),
                    "pen_self_pairs": GeomPairSelector(pairs=SELF_CONTACT_PAIRS).colliding,
                },
                weight=-1.0,
            ),
            "torque": FuncRewardCfg(
                func=normalized_joint_torques_l2,
                params={"actuator_force": forces.values, "nominal_force_range": actuators.default_force_range},
                weight=-1.0,
            ),
            "overcurrent": SustainedOvercurrentCfg(weight=-4.0),
        },
        terminations={
            "time_out": FuncTerminationCfg(func=time_out, time_out=True),
            "reference_end": FuncTerminationCfg(func=reference_end, time_out=True),
            "position": FuncTerminationCfg(
                func=object_position_error_exceeded,
                params={
                    "threshold": 0.05,
                    "object_pos": pen.position,
                    "palm_pos": palm.position,
                    "palm_quat": palm.quaternion,
                },
            ),
            "shaft": FuncTerminationCfg(
                func=object_shaft_direction_error_exceeded,
                params={
                    "threshold": math.radians(60.0),
                    "object_quat": pen.quaternion,
                    "palm_quat": palm.quaternion,
                },
            ),
        },
    )


registry.env(PEN_TASK)(ManagerEnv)


@registry.envcfg(SINGLE_AXIS_TASK)
def make_single_axis_pen_cfg() -> PenEnvCfg:
    """Use the single-axis recipe with the same sampling settings as multi-axis."""
    cfg = make_pen_cfg()
    cfg.commands["motion"].recipe_path = str(DATA_ROOT / "recipe/01_single_axis.json")
    return cfg


registry.env(SINGLE_AXIS_TASK)(ManagerEnv)


def pen_evaluation_cfg(*, single_axis: bool) -> tuple[str, PenEnvCfg]:
    """Keep the checkpoint task ID and playback recipe paired."""
    if single_axis:
        return SINGLE_AXIS_TASK, make_single_axis_pen_cfg().for_evaluation()
    return PEN_TASK, make_pen_cfg().for_evaluation()
