"""Critic output layout and manager-owned temporal lifecycle contracts."""

import pytest
import torch
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.math.quaternion import rotate_inverse
from motrix_env_core.sim.read import (
    JointPositionQuery,
    JointVelocityQuery,
    LinkPositionQuery,
    LinkQuaternionQuery,
    SitePositionQuery,
    SiteQuaternionQuery,
)
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.site import SiteSelector

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES
from wuji_mxlab.tasks.reorient.mdp.observations import goal_rot_err_6d_from_quats, normalized_joint_pos


def clean_components(env: ManagerEnv) -> tuple[torch.Tensor, ...]:
    """Source-order clean values, independent of manager history storage."""
    reads = env.sim.compile_reads(
        {
            "joint_pos": JointPositionQuery(selection=JointSelector(entity=None, names=JOINT_NAMES)),
            "joint_vel": JointVelocityQuery(selection=JointSelector(entity=None, names=JOINT_NAMES)),
            "tag_quat": SiteQuaternionQuery(selection=SiteSelector(entity=None, names=("right_wrist_tag",))),
            "tag_pos": SitePositionQuery(selection=SiteSelector(entity=None, names=("right_wrist_tag",))),
            "object_pos": LinkPositionQuery(selection=LinkSelector(entity=None, names="cube")),
            "object_quat": LinkQuaternionQuery(selection=LinkSelector(entity=None, names="cube")),
            "tip_pos": LinkPositionQuery(
                selection=LinkSelector(entity=None, names=tuple((f"right_finger{f}_link4" for f in range(1, 6))))
            ),
        }
    )
    reads.execute()
    sim = {name: reads.view(name) for name in reads.keys}
    action = env.action_terms["joint_pos"]
    joint = normalized_joint_pos(sim["joint_pos"], action.lower_limits, action.upper_limits)
    target = normalized_joint_pos(action.processed_action, action.lower_limits, action.upper_limits)
    return (
        joint,
        joint - target,
        rotate_inverse(sim["tag_quat"][:, 0], sim["object_pos"] - sim["tag_pos"][:, 0]),
        goal_rot_err_6d_from_quats(sim["object_quat"], env.command_terms["reorient"].command, sim["tag_quat"][:, 0]),
        action.previous().clone(),
        sim["joint_pos"] - action.default_joint_pos,
        sim["joint_vel"].clone(),
        ((sim["tip_pos"] - torch.tensor([0.0, 0.0, 0.5])) * 5).flatten(1),
    )


def repeated_history(env: ManagerEnv) -> torch.Tensor:
    return torch.cat([value[:, None].expand(-1, 3, -1).flatten(1) for value in clean_components(env)], dim=-1)


def current_policy_frame(env: ManagerEnv) -> torch.Tensor:
    """Latest frame of each policy term in declaration order: the Actor's single-frame input."""
    return torch.cat(clean_components(env)[:5], dim=-1)


@pytest.mark.integration
def test_critic_real_lifecycle_reset_order_history_and_pure_observe():
    from wuji_mxlab.tasks.reorient.reorient_env_cfg import make_reorient_cfg

    cfg = make_reorient_cfg()
    env = ManagerEnv(cfg, num_envs=4, seed=19, headless=True)
    state = env.reset()
    initial_components = clean_components(env)
    history_width = sum(value.shape[1] for value in initial_components) * 3
    torch.testing.assert_close(state.obs.value[:, :history_width], repeated_history(env))
    assert state.obs.policy.shape == (4, 69)
    assert env.observation_spec.policy.space.shape == (69,)
    current = current_policy_frame(env)
    # Noise applies only to measured joints and the two pose terms, never to targets or actions.
    delta = (state.obs.policy[:, :20] - current[:, :20]).abs()
    assert delta.any() and delta.max() <= 0.060001
    torch.testing.assert_close(state.obs.policy[:, 20:40], current[:, 20:40])
    torch.testing.assert_close(state.obs.policy[:, 49:], current[:, 49:69])
    assert state.obs.value.shape == (4, 413)  # Critic checkpoint input contract.
    assert env.observation_spec.value.space.shape == (413,)
    physics_cfg = cfg.shared["physics"]
    fixed = physics_cfg(
        BuildContext(cfg=cfg, actions=env.action_terms, commands=env.command_terms, num_envs=env.num_envs, seed=19)
    )
    dr = state.obs.value[:, -12:-6]
    torch.testing.assert_close(
        dr[:, 0], (fixed.friction[:, :, 0] / torch.tensor(physics_cfg.nominal_friction)[:, 0]).mean(1)
    )
    torch.testing.assert_close(dr[:, 2], (fixed.kp / torch.tensor(physics_cfg.nominal_kp)).mean(1))
    torch.testing.assert_close(dr[:, 3], (fixed.damping / torch.tensor(physics_cfg.nominal_damping)).mean(1))
    torch.testing.assert_close(dr[:, 5], fixed.geom_sizes[:, 0, 0])
    assert torch.isfinite(dr).all()
    initial = state.obs.value.clone()
    for _ in range(3):
        env.compute_observation(env.state)
    torch.testing.assert_close(state.obs.value, initial)
    # Privileged pose (9), velocities (6), disturbance (9), hold and window (2).
    progress = history_width + 26
    assert not state.obs.value[:, progress].any()
    state = env.step(torch.zeros(4, 20))
    torch.testing.assert_close(state.obs.value[:, progress], state.episode_steps.float() / cfg.max_episode_steps)
    current_components = clean_components(env)
    expected = torch.cat(
        [
            torch.stack((old, old, current), dim=1).flatten(1)
            for old, current in zip(initial_components, current_components, strict=True)
        ],
        dim=-1,
    )
    torch.testing.assert_close(state.obs.value[:, :history_width], expected)
    retained = torch.tensor([0, 2])
    steps = state.episode_steps[retained].clone()
    state = env.reset(torch.tensor([3, 1]))
    torch.testing.assert_close(state.obs.value[[3, 1], :history_width], repeated_history(env)[[3, 1]])
    # Explicit episode resets append a full observation even though only selected rows restart.
    torch.testing.assert_close(state.episode_steps[retained], steps)
    assert not state.episode_steps[[3, 1]].any()
    for current, after in zip(current_components, clean_components(env), strict=True):
        torch.testing.assert_close(after[retained], current[retained])
    advanced = torch.cat(
        [
            torch.stack((old, current, current), dim=1).flatten(1)
            for old, current in zip(initial_components, current_components, strict=True)
        ],
        dim=-1,
    )
    torch.testing.assert_close(state.obs.value[retained, :history_width], advanced[retained])
    torch.testing.assert_close(state.obs.value[:, progress], state.episode_steps.float() / cfg.max_episode_steps)
    # Simulator-only reset preserves the episode and its already-committed history.
    before = state.obs.value.clone()
    state = env.reset(torch.empty(0, dtype=torch.long), sim_reset_ids=torch.tensor([0]))
    assert state.obs.value[0, progress].item() == pytest.approx(1 / cfg.max_episode_steps)
    assert state.obs.value[1, progress] == 0
    torch.testing.assert_close(state.obs.value, before)
    env._episode_steps[2] = cfg.max_episode_steps - 1
    result = env.step(torch.zeros(4, 20))
    assert result.truncated[2]
    torch.testing.assert_close(result.obs.value[2, :history_width], repeated_history(env)[2])
    assert result.obs.value[2, progress] == 0
    assert result.metrics["step/reorient/cube_survival_steps"][2] == cfg.max_episode_steps
    assert torch.isfinite(result.obs.value).all()
    assert "step/reorient/orientation_error" in result.metrics
    assert result.episode_metrics["reorient/cube_survival_steps"].total[2] == cfg.max_episode_steps


@pytest.mark.integration
def test_critic_tracks_effective_parameter_writes_not_startup_samples():
    from motrix_env_core.sim.write import (
        ActuatorDampingWrite,
        ActuatorKpWrite,
        GeomFrictionWrite,
        LinkComWrite,
        LinkMassWrite,
    )

    from wuji_mxlab.tasks.reorient.reorient_env_cfg import make_reorient_cfg

    cfg = make_reorient_cfg()
    env = ManagerEnv(cfg, num_envs=3, seed=23, headless=True)
    env.reset()
    assert env.state.obs.value.shape == (3, 413)
    assert env.state.obs.policy.shape == (3, 69)
    physics = cfg.shared["physics"]
    sizes = physics(
        BuildContext(cfg=cfg, actions=env.action_terms, commands=env.command_terms, num_envs=3, seed=23)
    ).geom_sizes[:, 0, 0]
    torch.testing.assert_close(env.state.obs.value[:, -7], sizes)
    cube = GeomSelector(entity=None, names="cube")
    nominal_size = cube.default_size.resolve(env.sim.compile_model([cube.default_size]), context="cube size")
    program = env.sim.compile_writes(
        {
            "size": cube.write.size,
            "kp": ActuatorKpWrite(selection=ActuatorSelector(entity=None, names=physics.actuator_names)),
            "kd": ActuatorDampingWrite(selection=ActuatorSelector(entity=None, names=physics.actuator_names)),
            "friction": GeomFrictionWrite(selection=GeomSelector(entity=None, names=physics.geom_names)),
            "mass": LinkMassWrite(selection=LinkSelector(entity=None, names=("cube",))),
            "com": LinkComWrite(selection=LinkSelector(entity=None, names=(physics.com_link,))),
        },
        reset=False,
        forward_kinematics=False,
    )
    program.buffer("kp").copy_(torch.tensor(physics.nominal_kp) * 1.2)
    program.buffer("kd").copy_(torch.tensor(physics.nominal_damping) * 0.8)
    friction = torch.tensor(physics.nominal_friction)
    friction[:, 0] *= 1.1
    program.buffer("friction").copy_(friction)
    program.buffer("mass").copy_(torch.tensor(0.12 * 1.4))
    program.buffer("size").copy_(nominal_size * torch.tensor([1.0, 1.2, 1.4]))
    program.buffer("com").copy_(torch.tensor([0.001, -0.002, 0.003]))
    program.execute(torch.tensor([2, 0]))
    # A new episode samples the changed parameters; reading the current frame is cached.
    env.reset(torch.tensor([2, 0]))
    # The critic averages all three effective size ratios, not the startup sample.
    sizes[[2, 0]] = 1.2
    torch.testing.assert_close(env.state.obs.value[:, -7], sizes)
    # Joint damping is distinct from actuator KD and is zero in the nominal hand.
    expected = torch.tensor([1.1, 1.4, 1.2, 0.8, 0.0, 1.2]).expand(2, -1)
    torch.testing.assert_close(env.state.obs.value[[2, 0], -12:-6], expected)
    env.reset(torch.tensor([0]))
    env.compute_observation(env.state)
    torch.testing.assert_close(env.state.obs.value[[2, 0], -12:-6], expected)
    torch.testing.assert_close(env.state.obs.value[:, -7], sizes)
