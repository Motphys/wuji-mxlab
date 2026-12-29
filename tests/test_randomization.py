"""Supported DR invariance and the non-reset perturbation execution point."""

from types import SimpleNamespace

import pytest
import torch
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.events import EventManager
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.shared import build_shared_data
from motrix_env_core.sim.read import (
    JointPositionQuery,
    JointVelocityQuery,
    LinkAngularVelocityQuery,
    LinkLinearVelocityQuery,
)
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES
from wuji_mxlab.tasks.reorient.mdp.curriculums import DisturbanceCfg, update_disturbance_curriculum
from wuji_mxlab.tasks.reorient.mdp.randomization import FixedPhysicsCfg, write_fixed_physics
from wuji_mxlab.tasks.reorient.reorient_env_cfg import make_reorient_cfg
from wuji_mxlab.utils.curriculum import linear_progress


def configuration():
    return FixedPhysicsCfg(
        actuator_names=("motor",),
        nominal_kp=(4.0,),
        nominal_damping=(0.2,),
        geom_names=("pad",),
        nominal_friction=((1.0, 0.005, 0.0001),),
        mass_links=("finger",),
        nominal_mass=(0.02,),
        size_geoms=("cube",),
        size_group_ids=(0,),
        size_scale_ranges=((0.8, 1.2),),
        kp_log_uniform_scale=(0.75, 1.5),
        damping_log_uniform_scale=(0.5, 2.0),
        sliding_friction_uniform_scale=(0.5, 1.4),
        mass_uniform_scale=(0.4, 1.5),
        com_uniform_offset=(-0.003, 0.003),
    )


def build(cfg, count=4, seed=19):
    ctx = BuildContext(cfg=SimpleNamespace(ctrl_dt=0.02), actions={}, commands={}, num_envs=count, seed=seed)
    return build_shared_data({"physics": cfg}, ctx)["physics"]


def runtime(build_ctx, disturbance):
    return SimpleNamespace(
        shared=build_shared_data({"disturbance": disturbance}, build_ctx),
        episode_steps=torch.zeros(build_ctx.num_envs, dtype=torch.long),
        common_steps=torch.zeros((), dtype=torch.long),
        rand=RandomSource(),
        terminated=torch.zeros(build_ctx.num_envs, dtype=torch.bool),
    )


def test_fixed_world_samples_reproducible_bounded_and_reset_invariant():
    term = build(configuration(), count=128)
    other = build(configuration(), count=128)
    assert torch.equal(term.kp, other.kp)
    assert term.kp.unique().numel() > 1
    assert torch.all((term.kp / 4 >= 0.75) & (term.kp / 4 <= 1.5))
    assert torch.all((term.damping / 0.2 >= 0.5) & (term.damping / 0.2 <= 2))
    assert torch.all((term.mass / 0.02 >= 0.4) & (term.mass / 0.02 <= 1.5))
    assert torch.all((term.com >= -0.003) & (term.com <= 0.003))
    torch.testing.assert_close(term.friction[:, 0, 1:], torch.tensor([0.005, 0.0001]).expand(128, 2))


def test_play_preserves_baselines_without_changing_training_samples():
    cfg = make_reorient_cfg()
    before = build(cfg.shared["physics"])
    play = cfg.for_play()
    physics = play.shared["physics"]
    term = build(physics)
    torch.testing.assert_close(term.kp, torch.tensor(physics.nominal_kp).expand_as(term.kp))
    torch.testing.assert_close(term.damping, torch.tensor(physics.nominal_damping).expand_as(term.damping))
    torch.testing.assert_close(term.friction, torch.tensor(physics.nominal_friction).expand_as(term.friction))
    torch.testing.assert_close(term.com, torch.tensor(physics.nominal_com).expand_as(term.com))
    torch.testing.assert_close(term.geom_sizes, torch.ones_like(term.geom_sizes))
    after = build(cfg.shared["physics"])
    torch.testing.assert_close(after.kp, before.kp)
    assert not torch.equal(term.kp, before.kp)


def test_startup_writes_full_batch_from_shared_samples():
    term = build(configuration())
    ctx = SimpleNamespace(shared={"physics": term})
    ids = torch.arange(4)
    expected = {"kp": term.kp, "damping": term.damping, "friction": term.friction, "com": term.com, "mass": term.mass}
    outputs = {k: torch.empty_like(value) for k, value in expected.items()}
    nominal = torch.tensor([[0.1, 0.2, 0.3]])
    outputs["geom_sizes"] = torch.empty(4, 1, 3)
    write_fixed_physics(ctx, ids, sim_writes=outputs, nominal_sizes=nominal)
    for k, value in expected.items():
        torch.testing.assert_close(outputs[k], value)
    torch.testing.assert_close(outputs["geom_sizes"], term.geom_sizes * nominal)


def test_disturbance_curriculum_uses_completed_episode_lengths():
    build_ctx = BuildContext(cfg=SimpleNamespace(max_common_steps=100), actions={}, commands={}, num_envs=4, seed=1)
    ctx = runtime(build_ctx, DisturbanceCfg(adaptive_target_steps=10, min_adaptive_scale=0.1))
    scale = ctx.shared["disturbance"].adaptive_scale
    ctx.episode_steps[:] = torch.tensor([10, 5, 10, 0])
    ctx.terminated[[1, 3]] = True
    rates = {"survival_increment": 0.4, "early_drop_penalty": 0.2}
    update_disturbance_curriculum(ctx, torch.tensor([2, 3]), **rates)
    assert scale.item() == pytest.approx(0.2)  # Only one of four lanes reached the target in this reset.
    update_disturbance_curriculum(ctx, torch.tensor([1]), **rates)
    assert scale.item() == pytest.approx(0.175)
    assert ctx.episode_steps.tolist() == [10, 5, 10, 0]


def test_linear_progress():
    assert linear_progress(torch.tensor(10_000), 10_000, 120_000) == 0
    assert linear_progress(torch.tensor(120_000), 10_000, 120_000) == 1
    assert linear_progress(torch.tensor(65_000), 10_000, 120_000) == 0.5


class Program:
    def __init__(self):
        self.values = torch.full((4, 1, 3), -999.0)
        self.executed = []

    def buffer(self, name):
        assert name.endswith("['velocity']")
        return self.values

    def execute(self, ids):
        self.executed.append(ids.clone())


class Backend:
    def __init__(self):
        self.program = Program()

    def compile_writes(self, writes, *, reset):
        assert not reset
        return self.program


def event_runtime(interval: float):
    cfg = make_reorient_cfg()
    event_cfg = cfg.events["object_disturbance"]
    event_cfg.interval_range_s = (interval, interval)
    build_ctx = BuildContext(cfg=cfg, actions={}, commands={}, num_envs=4, seed=22)
    ctx = runtime(build_ctx, cfg.shared["disturbance"])
    ctx.dt = 0.02
    ctx.sim = {"object_linvel": torch.tensor([[1.0, 2.0, 3.0]]).repeat(4, 1)}
    backend = Backend()
    manager = EventManager({"object_disturbance": event_cfg}, build_ctx)
    manager.bind_calls(
        {LinkLinearVelocityQuery(selection=LinkSelector(entity=None, names="cube")): "object_linvel"},
        {},
        sim=backend,
    )
    manager.reset(torch.arange(4))
    return manager, backend.program, ctx


def test_interval_event_full_outputs_warmup_gate_and_velocity_cache():
    manager, program, ctx = event_runtime(0.02)
    ctx.episode_steps[:] = torch.tensor([150, 149, 150, 200])
    ctx.common_steps.fill_(400_000)
    disturbance = ctx.shared["disturbance"]
    disturbance.adaptive_scale.fill_(1)
    disturbance.direction.fill_(9)
    disturbance.velocity.fill_(9)
    velocity = ctx.sim["object_linvel"].clone()
    manager.apply_interval(ctx, 0.02, sim_states=ctx.sim)
    assert program.executed[0].tolist() == [0, 1, 2, 3]
    delta = program.values[:, 0] - velocity
    active = torch.tensor([0, 2, 3])
    assert torch.all(delta[active].norm(dim=-1) >= 0.05 - 1e-6)
    assert torch.all(delta[active].norm(dim=-1) <= 0.15 + 1e-6)
    torch.testing.assert_close(disturbance.direction[active].norm(dim=-1), torch.ones(3))
    torch.testing.assert_close(delta, disturbance.velocity[:, :3])
    assert not disturbance.velocity[:, 3:].any()
    assert not disturbance.velocity[1].any()
    assert not disturbance.direction[1].any()
    torch.testing.assert_close(ctx.sim["object_linvel"], velocity)  # previous endpoint remains unchanged


def test_interval_warmup_only_event_completely_initializes_compact_output():
    manager, program, ctx = event_runtime(0.02)
    disturbance = ctx.shared["disturbance"]
    disturbance.velocity.fill_(9)
    disturbance.direction.fill_(9)
    manager.apply_interval(ctx, 0.02, sim_states=ctx.sim)
    torch.testing.assert_close(program.values[:, 0], ctx.sim["object_linvel"])
    assert not disturbance.velocity.any()
    assert not disturbance.direction.any()


def test_interval_partial_episode_reset_reschedules_only_selected_clock():
    manager, program, ctx = event_runtime(0.1)
    manager.apply_interval(ctx, 0.06, sim_states=ctx.sim)
    assert not program.executed
    # This is the framework's episode-only reset entrypoint. Sim-only resets
    # leave the EventManager alone, so every untouched lane retains its deadline.
    manager.reset(torch.tensor([1]))
    manager.apply_interval(ctx, 0.04, sim_states=ctx.sim)
    assert program.executed[-1].tolist() == [0, 2, 3]
    manager.apply_interval(ctx, 0.06, sim_states=ctx.sim)
    assert program.executed[-1].tolist() == [1]


@pytest.mark.integration
def test_real_manager_compiles_fixed_dr_and_nonreset_velocity_write():
    from motrix_env_core.manager.env import ManagerEnv

    cfg = make_reorient_cfg()
    cfg.events["object_disturbance"].interval_range_s = (0.02, 0.02)
    cfg.events["object_disturbance"].params["warmup_time_s"] = 0.0
    env = ManagerEnv(cfg, num_envs=4, seed=31, headless=True)
    env.reset()
    from motrix_env_core.sim.read import ActuatorKpQuery, DofVelocityQuery
    from motrix_env_core.sim.selection.actuator import ActuatorSelector

    reads = env.sim.compile_reads(
        {"kp": ActuatorKpQuery(selection=ActuatorSelector(entity=None, names=cfg.shared["physics"].actuator_names))}
    )
    reads.execute()
    expected = cfg.shared["physics"](
        BuildContext(cfg=cfg, actions=env.action_terms, commands=env.command_terms, num_envs=4, seed=31)
    )
    torch.testing.assert_close(reads["kp"], expected.kp)
    snapshot = reads["kp"].clone()
    # Inspect the event write before physics, where an exact delta-v contract
    # can be tested independently of contact dynamics and integration.
    velocity_reads = env.sim.compile_reads(
        {
            **{
                "object_linvel": LinkLinearVelocityQuery(selection=LinkSelector(entity=None, names="cube")),
                "object_angvel": LinkAngularVelocityQuery(selection=LinkSelector(entity=None, names="cube")),
                "joint_pos": JointPositionQuery(selection=JointSelector(entity=None, names=JOINT_NAMES)),
                "joint_vel": JointVelocityQuery(selection=JointSelector(entity=None, names=JOINT_NAMES)),
            },
            "dof_vel": DofVelocityQuery(),
        }
    )
    velocity_reads.execute()
    before = {key: velocity_reads[key].clone() for key in velocity_reads.keys}
    endpoint = env._sim_reads.view(
        env._term_query_keys[LinkLinearVelocityQuery(selection=LinkSelector(entity=None, names="cube"))]
    ).clone()
    env._event_manager.apply_interval(
        env._compiled_manager_program.context, cfg.ctrl_dt, sim_states=env._compiled_manager_program.sim_states
    )
    velocity_reads.execute()
    # Native link velocity reads are derived endpoint caches; raw generalized
    # velocities observe the write immediately without forcing a query refresh.
    dof_delta = velocity_reads["dof_vel"] - before["dof_vel"]
    expected_delta = torch.zeros_like(dof_delta)
    disturbance = env._compiled_manager_program.context.shared["disturbance"]
    expected_delta[:, :3] = disturbance.velocity[:, :3]
    # Canonical base placement is backend-owned. Compare the complete delta
    # multiset: exactly the three requested components change, all others stay.
    torch.testing.assert_close(dof_delta.sort(dim=-1).values, expected_delta.sort(dim=-1).values)
    assert (disturbance.velocity[:, :3].norm(dim=-1) > 0).all()
    previous = disturbance.velocity.clone()
    env.reset(torch.tensor([3]), sim_reset_ids=torch.tensor([1]))
    assert not disturbance.velocity[[3, 1]].any()
    assert not disturbance.direction[[3, 1]].any()
    torch.testing.assert_close(disturbance.velocity[[0, 2]], previous[[0, 2]])
    for key in ("object_angvel", "joint_pos", "joint_vel"):
        torch.testing.assert_close(velocity_reads[key], before[key])
    torch.testing.assert_close(
        env._sim_reads.view(
            env._term_query_keys[LinkLinearVelocityQuery(selection=LinkSelector(entity=None, names="cube"))]
        ),
        endpoint,
    )
    for _ in range(3):
        state = env.step(torch.zeros(4, 20))
        assert torch.isfinite(state.reward).all()
        assert not env._sim_reset_requested.any()
    assert int(env.common_steps) == 3
    env.reset(torch.tensor([3, 1]))
    reads.execute()
    torch.testing.assert_close(reads["kp"], snapshot)
    assert int(env.common_steps) == 3
    assert env.state.episode_steps[[3, 1]].tolist() == [0, 0]

    disturbance = env._manager_context.shared["disturbance"]
    initial_scale = disturbance.adaptive_scale.item()
    env.state.episode_steps.fill_(disturbance.target_steps)
    disturbance.velocity.fill_(1)
    env.reset(torch.tensor([3]), sim_reset_ids=torch.tensor([1]))
    increment = cfg.events["disturbance_curriculum"].params["survival_increment"]
    assert disturbance.adaptive_scale.item() == pytest.approx(initial_scale + increment / env.num_envs)
    assert not disturbance.velocity[[3, 1]].any()
    assert env.state.episode_steps[1] == disturbance.target_steps


def test_cube_mass_only_rejected():
    with pytest.raises(ValueError, match="mass-only"):
        build(FixedPhysicsCfg(mass_links=("cube",), nominal_mass=(0.1,)))
