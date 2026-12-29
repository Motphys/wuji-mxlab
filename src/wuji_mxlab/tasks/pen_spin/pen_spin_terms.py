"""pen_spin observation and diagnostic term bindings."""

import torch
from motrix_env_core.manager.metrics import FuncMetricCfg
from motrix_env_core.manager.observations import FuncObservationCfg, ManagerObservationGroupCfg, UniformNoiseCfg
from motrix_env_core.mdp.observations import actions_obs, body_joint_pos_rel_obs, body_joint_vel_obs, command_obs
from motrix_env_core.mdp.rewards import action_rate_reward
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES
from wuji_mxlab.tasks.pen_spin.mdp import observations as obs
from wuji_mxlab.tasks.pen_spin.mdp.metrics import (
    action_acc_sq,
    actuator_saturation_share,
    joint_vel_rms,
)
from wuji_mxlab.tasks.pen_spin.sensors import (
    ACTUATOR_NAMES,
    FORCE_SENSOR_NAMES,
)


def pen_observations(
    joints: JointSelector, pen: LinkSelector, palm: LinkSelector, links: LinkSelector
) -> dict[str, ManagerObservationGroupCfg]:
    defaults = torch.zeros(len(JOINT_NAMES), dtype=torch.float32)
    camera = obs.ObjectPoseCameraCfg(history_length=3)
    link_inputs = {"link_pos": links.position, "palm_pos": palm.position, "palm_quat": palm.quaternion}
    velocity_scale = 0.25
    policy = ManagerObservationGroupCfg(
        enable_corruption=True,
        terms={
            "motion": FuncObservationCfg(func=command_obs, params={"command_name": "motion"}),
            "joint_pos": FuncObservationCfg(
                func=obs.biased_joint_position,
                params={"joint_pos": joints.position, "defaults": defaults},
                noise=UniformNoiseCfg(amplitude=0.015),
            ),
            "joint_vel": FuncObservationCfg(
                func=body_joint_vel_obs,
                params={"dof_vel": joints.velocity},
                noise=UniformNoiseCfg(amplitude=0.05),
                scale=velocity_scale,
            ),
            "object_pose": camera,
            "last_action": FuncObservationCfg(func=actions_obs, params={"action_name": "joint_pos"}),
        },
    )
    value = ManagerObservationGroupCfg(
        terms={
            "motion": FuncObservationCfg(func=command_obs, params={"command_name": "motion"}),
            "joint_pos": FuncObservationCfg(
                func=body_joint_pos_rel_obs, params={"joint_pos": joints.position, "defaults": defaults}
            ),
            "joint_vel": FuncObservationCfg(
                func=body_joint_vel_obs, params={"dof_vel": joints.velocity}, scale=velocity_scale
            ),
            "object_pose": FuncObservationCfg(
                func=obs.object_axis_points_wrist_local_bounded,
                params={
                    "radius": camera.radius,
                    "bounded_scale_m": camera.bounded_scale_m,
                    "object_pos": pen.position,
                    "object_quat": pen.quaternion,
                    "palm_pos": palm.position,
                    "palm_quat": palm.quaternion,
                },
            ),
            "last_action": FuncObservationCfg(func=actions_obs, params={"action_name": "joint_pos"}),
            "link_pos": FuncObservationCfg(func=obs.link_pos_wrist_local, params=link_inputs.copy()),
            "joint_position_error": FuncObservationCfg(
                func=obs.joint_position_error, params={"joint_pos": joints.position}
            ),
            "link_position_error": FuncObservationCfg(func=obs.link_position_error, params=link_inputs.copy()),
        }
    )
    return {"policy": policy, "value": value}


def pen_diagnostics_cfg() -> dict[str, FuncMetricCfg]:
    """Independent per-environment diagnostics, reduced by the metrics manager."""
    return {
        "pen/action_rate_sq": FuncMetricCfg(func=action_rate_reward, params={"action_name": "joint_pos"}),
        "pen/action_acc_sq": FuncMetricCfg(func=action_acc_sq),
        "pen/joint_vel_rms_rad_s": FuncMetricCfg(
            func=joint_vel_rms,
            params={"joint_vel": JointSelector(entity=None, names=JOINT_NAMES).velocity},
        ),
        "pen/actuator_saturation_share": FuncMetricCfg(
            func=actuator_saturation_share,
            params={
                "actuator_force": SensorSelector(names=FORCE_SENSOR_NAMES).values,
                "force_range": ActuatorSelector(entity=None, names=ACTUATOR_NAMES).force_range,
            },
        ),
    }
