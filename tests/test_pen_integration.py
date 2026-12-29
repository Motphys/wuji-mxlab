"""Reference-end truncation and auto-reset observations."""

import pytest
import torch
from motrix_env_core.manager.env import ManagerEnv

from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import make_pen_cfg


@pytest.mark.integration
def test_reference_end_and_timeout_are_distinct_truncations_with_fresh_observations() -> None:
    cfg = make_pen_cfg().for_play()
    # Isolate the lifecycle contract from a deliberately discontinuous final pose.
    cfg.terminations.pop("position")
    cfg.terminations.pop("shaft")
    env = ManagerEnv(cfg, num_envs=2, seed=42, headless=True)
    state = env.reset()
    torch.testing.assert_close(state.obs.policy[:, :109], state.obs.value[:, :109])
    torch.testing.assert_close(state.obs.policy[:, 141:147], state.obs.value[:, 129:135])
    torch.testing.assert_close(state.obs.policy[:, 147:], state.obs.value[:, 135:155])
    motion = env.command_terms["motion"]
    motion.time_steps[0] = motion.trajectory_lengths[0] - 1
    env.state.episode_steps[1] = cfg.max_episode_steps - 1
    motion._publish()
    state = env.step(torch.zeros(2, 20))
    assert not state.terminated.any()
    assert state.truncated.all()
    assert state.metrics["reference_end"].tolist() == [True, False]
    assert state.metrics["time_out"].tolist() == [False, True]
    assert state.obs.policy.shape == (2, 167)
    assert state.obs.value.shape == (2, 301)
    assert torch.isfinite(state.obs.policy).all()
    torch.testing.assert_close(state.obs.policy[:, :109], state.obs.value[:, :109])
    torch.testing.assert_close(state.obs.policy[:, 141:147], state.obs.value[:, 129:135])
    torch.testing.assert_close(state.obs.policy[:, 147:], state.obs.value[:, 135:155])
    assert (motion.time_steps < 0).all()


@pytest.mark.integration
def test_auto_reset_camera_first_sample_cannot_drop_a_frame() -> None:
    cfg = make_pen_cfg()
    cfg.terminations = {"time_out": cfg.terminations["time_out"]}
    camera = cfg.observations["policy"].terms["object_pose"]
    camera.dropout_enter_prob = camera.dropout_continue_prob = 1.0
    camera.dropout_max_ticks = 1
    camera.lag_ticks = (0, 0)
    env = ManagerEnv(cfg, num_envs=2, seed=42, headless=True)
    state = env.reset()
    state.episode_steps[0] = cfg.max_episode_steps - 1
    state = env.step(torch.zeros(2, 20))
    assert state.truncated.tolist() == [True, False]
    first = state.obs.policy[0, 129:135].clone()
    state = env.step(torch.zeros(2, 20))
    # The first actual dropout should still be available after the reset sample.
    torch.testing.assert_close(state.obs.policy[0, 129:135], first)


@pytest.mark.integration
def test_camera_partial_reset_resamples_all_rows_without_stepping_survivors() -> None:
    cfg = make_pen_cfg()
    camera = cfg.observations["policy"].terms["object_pose"]
    camera.bias_position_m = camera.bias_orientation_rad = (0.0, 0.0)
    camera.noise_position_m = camera.noise_orientation_rad = (0.0, 0.0)
    camera.dropout_enter_prob = 0.0
    camera.lag_ticks = (1, 1)
    cfg.terminations = {"time_out": cfg.terminations["time_out"]}
    env = ManagerEnv(cfg, num_envs=4, seed=42, headless=True)
    axis = slice(129, 147)
    state = env.reset()
    first = state.obs.value[:, axis].clone()
    torch.testing.assert_close(state.obs.policy[:, 141:147], first[:, :6])
    state = env.step(torch.zeros(4, 20))
    torch.testing.assert_close(state.obs.policy[:, 141:147], first[:, :6])

    selected = torch.tensor([3, 1])
    retained = torch.tensor([0, 2])
    before = state.obs.value[retained].clone()
    steps = state.episode_steps[retained].clone()
    state = env.reset(selected)
    # Unselected physics and episode clocks stay put, but their delayed camera receives a new sample.
    torch.testing.assert_close(state.obs.value[retained], before)
    torch.testing.assert_close(state.episode_steps[retained], steps)
    assert not state.episode_steps[selected].any()
    torch.testing.assert_close(state.obs.policy[retained, 141:147], before[:, 129:135])
    torch.testing.assert_close(state.obs.policy[selected, 141:147], state.obs.value[selected, 129:135])
    previous = state.obs.value[:, 129:135].clone()
    state = env.step(torch.zeros(4, 20))
    torch.testing.assert_close(state.obs.policy[:, 141:147], previous)


@pytest.mark.integration
def test_policy_joint_noise_and_encoder_bias_do_not_leak_into_value() -> None:
    cfg = make_pen_cfg()
    env = ManagerEnv(cfg, num_envs=4, seed=42, headless=True)
    state = env.reset()
    policy = state.obs.policy
    value = state.obs.value
    bias = env._manager_context.shared["encoder_bias"]
    pos_noise = policy[:, 89:109] - value[:, 89:109] - bias
    vel_noise = policy[:, 109:129] - value[:, 109:129]
    assert 0 < pos_noise.abs().max() <= cfg.observations["policy"].terms["joint_pos"].noise.amplitude + 1e-6
    velocity = cfg.observations["policy"].terms["joint_vel"]
    assert 0 < vel_noise.abs().max() <= velocity.noise.amplitude * velocity.scale + 1e-6
    motion = env.command_terms["motion"]
    torch.testing.assert_close(value[:, 89:109], value[:, 218:238] + motion.joint_pos)
    torch.testing.assert_close(value[:, 155:218], value[:, 238:] + motion.link_pos.flatten(1))


@pytest.mark.integration
@pytest.mark.parametrize("substeps", [1, 2])
def test_actor_and_critic_observe_endpoint_velocity(substeps: int) -> None:
    from motrix_env_core.sim.selection.joint import JointSelector

    from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES

    cfg = make_pen_cfg().for_play()
    cfg.sim.dt = cfg.ctrl_dt / substeps
    assert {"pen_disturbance", "fingertip_disturbance"}.isdisjoint(cfg.events)
    cfg.terminations = {"time_out": cfg.terminations["time_out"]}
    env = ManagerEnv(cfg, num_envs=3, seed=42, headless=True)
    env.reset()
    reads = env.sim.compile_reads({"v": JointSelector(entity=None, names=JOINT_NAMES).velocity})
    for i in range(3):
        state = env.step(torch.full((3, 20), 0.4))
        assert not state.done.any()
        if i == 1:
            state = env.reset(torch.tensor([0]))
        reads.execute()
        expected = reads.view("v") * 0.25
        torch.testing.assert_close(state.obs.policy[:, 109:129], expected)
        torch.testing.assert_close(state.obs.value[:, 109:129], expected)


@pytest.mark.integration
def test_multi_axis_wrench_after_warmup_and_reset() -> None:
    from motrix_env_core import registry

    cfg = make_pen_cfg()
    cfg.shared["disturbance_schedule"].initial_control_steps = 240000
    cfg.terminations = {"time_out": cfg.terminations["time_out"]}
    env = ManagerEnv(cfg, num_envs=4, seed=42, headless=True)
    env.reset()
    pen = env._event_manager.terms["pen_disturbance"].dispatch
    tips = env._event_manager.terms["fingertip_disturbance"].dispatch
    tips.time_left.zero_()
    env.state.episode_steps.fill_(51)
    env.step(torch.zeros(4, 20))
    assert pen.wrench.abs().sum() > 0 and tips.wrench.abs().sum() > 0
    env.reset(torch.tensor([1]), sim_reset_ids=torch.tensor([2]))
    for runtime in (pen, tips):
        assert not runtime.wrench[1:3].any()
        assert runtime.wrench[0].abs().sum() > 0
    assert isinstance(registry.make("wuji-hand2-pen-spin", num_envs=2, seed=42), ManagerEnv)
