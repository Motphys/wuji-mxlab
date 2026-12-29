"""reorient observation and diagnostic term bindings."""

import torch
from motrix_env_core.manager.observations import FuncObservationCfg, ManagerObservationGroupCfg, UniformNoiseCfg
from motrix_env_core.mdp.observations import body_joint_vel_obs, link_linear_vel_obs
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.site import SiteSelector

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES
from wuji_mxlab.tasks.reorient.mdp import observations as obs
from wuji_mxlab.tasks.reorient.mdp.randomization import (
    FixedPhysicsCfg,
)


def _hand_terms() -> dict[str, FuncObservationCfg]:
    joints = JointSelector(entity=None, names=JOINT_NAMES)
    cube = LinkSelector(entity=None, names="cube")
    tag = SiteSelector(entity=None, names=("right_wrist_tag",))
    return {
        "joint_position": FuncObservationCfg(
            func=obs.joint_pos_limit_normalized,
            params={"joint_pos": joints.position},
        ),
        "joint_target_error": FuncObservationCfg(
            func=obs.joint_pos_target_error,
            params={"joint_pos": joints.position},
        ),
        "object_position": FuncObservationCfg(
            func=obs.cube_pos_in_tag,
            params={
                "object_pos": cube.position,
                "tag_pos": tag.position,
                "tag_quat": tag.quaternion,
            },
        ),
        "goal_rotation": FuncObservationCfg(
            func=obs.goal_rot_err_6d,
            params={
                "object_quat": cube.quaternion,
                "tag_quat": tag.quaternion,
            },
        ),
        "previous_action": FuncObservationCfg(func=obs.previous_raw_action),
    }


def policy_group(*, corruption: bool = True) -> ManagerObservationGroupCfg:
    terms = _hand_terms()
    if corruption:
        terms["joint_position"].noise = UniformNoiseCfg(amplitude=0.06)
        terms["object_position"].params["injection_prob"] = 0.02
        terms["object_position"].noise = UniformNoiseCfg(amplitude=0.008)
        terms["goal_rotation"].params.update(injection_prob=0.02, noise_std=0.05)
    return ManagerObservationGroupCfg(terms=terms, history_length=1, enable_corruption=corruption)


def _physics_term(physics: FixedPhysicsCfg) -> FuncObservationCfg:
    actuators = ActuatorSelector(entity=None, names=physics.actuator_names)
    joints = JointSelector(entity=None, names=JOINT_NAMES)
    cube = LinkSelector(entity=None, names=("cube",))
    geom = GeomSelector(entity=None, names="cube")
    return FuncObservationCfg(
        func=obs.dr_params_privileged,
        params={
            "friction": GeomSelector(entity=None, names=physics.geom_names).friction,
            "nominal_friction": torch.tensor(physics.nominal_friction, dtype=torch.float32)[:, 0],
            "mass": cube.mass,
            "nominal_mass": cube.default_mass,
            "kp": actuators.kp,
            "nominal_kp": torch.tensor(physics.nominal_kp, dtype=torch.float32),
            "kd": actuators.damping,
            "nominal_kd": torch.tensor(physics.nominal_damping, dtype=torch.float32),
            "damp": joints.damping,
            "nominal_damp": joints.default_damping,
            "size": geom.size,
            "nominal_size": geom.default_size,
        },
    )


def value_group(physics: FixedPhysicsCfg) -> ManagerObservationGroupCfg:
    joints = JointSelector(entity=None, names=JOINT_NAMES)
    cube = LinkSelector(entity=None, names="cube")
    history = _hand_terms()
    history.update(
        {
            "joint_offset": FuncObservationCfg(
                func=obs.joint_offset,
                params={"joint_pos": joints.position},
            ),
            "joint_velocity": FuncObservationCfg(
                func=body_joint_vel_obs,
                params={"dof_vel": joints.velocity},
            ),
            "fingertip_position": FuncObservationCfg(
                func=obs.fingertip_position,
                params={
                    "offset": torch.tensor((0.0, 0.0, 0.5)),
                    "tip_pos": LinkSelector(
                        entity=None, names=tuple(f"right_finger{f}_link4" for f in range(1, 6))
                    ).position,
                },
            ),
        }
    )
    for term in history.values():
        term.history_length = 3
    return ManagerObservationGroupCfg(
        terms={
            **history,
            "object_position_current": FuncObservationCfg(
                func=obs.cube_pos_in_tag, params=history["object_position"].params.copy()
            ),
            "goal_rotation_current": FuncObservationCfg(
                func=obs.goal_rot_err_6d, params=history["goal_rotation"].params.copy()
            ),
            "object_linear_velocity": FuncObservationCfg(
                func=link_linear_vel_obs, params={"linear_velocity": cube.linear_velocity}
            ),
            "object_angular_velocity": FuncObservationCfg(
                func=obs.root_ang_vel_w, params={"object_angvel": cube.angular_velocity}
            ),
            "disturbance_direction": FuncObservationCfg(func=obs.perturbation_direction),
            "disturbance_velocity": FuncObservationCfg(func=obs.perturbation_velocity),
            "command_progress": FuncObservationCfg(func=obs.command_state_progress),
            "cage_progress": FuncObservationCfg(func=obs.cage_counter_progress),
            "dr_params": _physics_term(physics),
            "palm_rotation": FuncObservationCfg(
                func=obs.palm_rot_6d_w,
                params={"palm_quat": LinkSelector(entity=None, names="right_palm_link").quaternion},
            ),
        }
    )
