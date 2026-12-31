"""Check real Wuji transitions against their simulator-free SuperMimic heads."""

from dataclasses import asdict

import pytest
import torch
import yaml
from motrix_env_core import registry
from motrix_rl_supermimic.config import AgentCfg
from motrix_rl_supermimic.imagined_task import ImaginedTask
from motrix_rl_supermimic.networks import WorldModel
from motrix_rl_supermimic.wm_graph import FlattenFullLoss

from scripts.training.average_supermimic import average_policy
from scripts.training.diagnose_supermimic import diagnose
from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import HAND_CONTACT_GEOMS
from wuji_mxlab.tasks.pen_spin.supermimic import TASK as PEN
from wuji_mxlab.tasks.reorient.supermimic import TASK as CUBE
from wuji_mxlab.tasks.reorient.supermimic.state import Row
from wuji_mxlab.tasks.supermimic.contacts import grasp_term
from wuji_mxlab.utils.play_runner import load_actor
from wuji_mxlab.utils.supermimic_policy import LAYOUTS, SuperMimicActor, read_policy_checkpoint


@pytest.mark.integration
@pytest.mark.parametrize("task", [PEN, CUBE])
def test_replay_and_native_terms(task):
    with torch.compiler.set_stance("force_eager"):
        env = registry.make(task, num_envs=8, seed=22)
        env.reset()
        model = ImaginedTask(env.cfg.for_imagined(), "cpu")
        rng = torch.Generator().manual_seed(103)
        for step in range(26):  # Cover the cube's action warmup and both difference orders.
            if step == 25:
                env.state.episode_steps[0] = env.cfg.max_episode_steps - 1
            result = env.step(0.25 * torch.randn(8, 20, generator=rng))
            row = env.snapshot_transition(result)
            current = model.world_state.unpack(row["s"])
            endpoint = model.world_state.unpack(row["s1"])
            keep = ~row["done"]
            assert keep.any()
            ctx = model.contexts.context(
                row["f"] + 1, state=row["s1"], action=row["a"], previous=row["a_prev"], xi=row["xi"]
            )
            for call, key in (
                (model.heads.observation, "policy"),
                (model.heads.critic_observation, "value"),
                (model.heads.goal, "goal"),
            ):
                torch.testing.assert_close(call(ctx)[keep], result.obs[key][keep], atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(model.heads.reward(ctx)[keep], row["r"][keep], atol=2e-6, rtol=1e-5)
            # Feed measured increments to check integration separately from learned prediction accuracy.
            stats = model.world_state.statistics(current, endpoint, structured=True)
            predicted = model.world_state.integrate(
                current, stats.targets, action=row["a"], context=row["xi"], structured=True
            )
            if task == PEN:
                torch.testing.assert_close(predicted["control"][keep], endpoint["control"][keep])
                torch.testing.assert_close(predicted["load"][keep], endpoint["load"][keep])
                torch.testing.assert_close(predicted["pen"][keep, 93:105], endpoint["pen"][keep, 93:105])
            else:
                actual = Row.read(endpoint["cube"][keep])
                imagined = Row.read(predicted["cube"][keep])
                torch.testing.assert_close(imagined.targets, actual.targets)
                torch.testing.assert_close(imagined.actions, actual.actions)
                torch.testing.assert_close(imagined.clock, actual.clock)
                torch.testing.assert_close(imagined.value[:, :372], actual.value[:, :372], atol=3e-6, rtol=1e-5)
        assert row["done"][0]
        if task == CUBE:
            assert not Row.read(endpoint["cube"]).value[0].any()
        else:
            assert not endpoint["pen"][0, 53:].any()


@pytest.mark.integration
def test_pen_hold_and_clip_boundaries():
    with torch.compiler.set_stance("force_eager"):
        env = registry.make(PEN, num_envs=9, seed=1)
        env.reset()
        command = env.command_terms["motion"]
        command.trajectory_ids.copy_(torch.arange(9))
        model = ImaginedTask(env.cfg.for_imagined(), "cpu")
        command.time_steps.fill_(-1)
        command._publish()
        before = command.frame.clone()
        command.time_steps.zero_()
        command._publish()
        torch.testing.assert_close(command.frame, before + 1)
        torch.testing.assert_close(model.imagination.goals(before), command.command)
        command.time_steps.copy_(command.trajectory_lengths - 1)
        command._publish()
        torch.testing.assert_close(model.imagination.goals(command.frame), command.command)
        assert not model.imagination.valid_starts(command.frame, 1).any()
        assert model.imagination.valid_starts(command.frame - 1, 1).all()


@pytest.mark.parametrize("task", [PEN, CUBE])
def test_saved_policy_uses_native_goal_slice(tmp_path, task):
    native = task.removesuffix("-supermimic")
    width, start, end = LAYOUTS[native]
    agent = AgentCfg(hidden=32, pi_ref_skip=False)
    sm = SuperMimicActor(native, agent, width, 20, None).eval()
    model = ImaginedTask(registry.make_env_config(task).for_imagined(), "cpu")
    path = tmp_path / "policy_ema.pt"
    torch.save(dict(pi=sm.actor.state_dict(), observation_spec=model.heads.observation_spec, goal_frames=1), path)
    (tmp_path / "task_config.yaml").write_text(
        yaml.safe_dump(dict(task=dict(env=task, algo="supermimic"), algo=dict(agent=asdict(agent))))
    )
    loaded = load_actor(path, None, width, 20, "checkpoint", native)
    obs = torch.randn(4, width)
    frame = torch.cat((obs[:, :start], obs[:, end:]), -1)
    expected = sm.actor(frame[:, None], obs[:, start:end])
    torch.testing.assert_close(loaded.mean(obs), expected)
    with pytest.raises(ValueError, match="does not match"):
        load_actor(path, None, width, 20, "checkpoint", native + "-single-axis")


@pytest.mark.parametrize("object_geoms", [1, 3])
def test_grasp_groups_include_covers_fingertips_and_caps(object_geoms):
    term = grasp_term(None)
    mask = torch.zeros(3, len(HAND_CONTACT_GEOMS), object_geoms)
    mask[0, HAND_CONTACT_GEOMS.index("right_palm_cover_hull_col"), 0] = 1
    mask[1, HAND_CONTACT_GEOMS.index("right_finger3_link1_cover_col"), -1] = 1
    mask[1, HAND_CONTACT_GEOMS.index("right_finger3_link1_col"), 0] = 1
    mask[1, HAND_CONTACT_GEOMS.index("right_finger5_tip_sensor_col"), -1] = 1
    expected = torch.zeros(3, 21)
    expected[0, 0] = 1
    expected[1, [9, 20]] = 1
    torch.testing.assert_close(term.dispatch(mask.flatten(1)), expected)


@pytest.mark.integration
def test_contact_logits_recur_and_32_step_supervision_respects_mask():
    with torch.compiler.set_stance("force_eager"), torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        env = registry.make(PEN, num_envs=4, seed=1)
        env.reset()
        model = ImaginedTask(env.cfg.for_imagined(), "cpu")
        world = model.world_state
        wm = WorldModel(
            world,
            model.dynamics_context_dim,
            hidden=(32, 32),
            structured=True,
            dt=model.heads.dt,
            action_dim=20,
            probes=model.imagination.dynamics_probes,
            context_indices=model.world_context.dynamics_indices,
        )
        row = env.snapshot_transition(env.step(torch.randn(4, 20) * 0.15))
        wm.update_norms(row["s"], row["s1"], row["a"], row["xi"])
        # The framework zero-initializes the prediction head. Give it a small
        # nonzero dependence on its inputs to test the full gradient path.
        torch.nn.init.normal_(wm.net[-1].weight, std=0.005)
        action = row["a"].requires_grad_()
        context = model.heads.normalize_context(row["xi"])
        first, _, raw = wm.transition(world.unpack(row["s"]), action, context)
        grasp = world.prediction_slices["grasp"]
        torch.testing.assert_close(first["grasp"], raw[:, grasp].sigmoid())
        assert first["contact"].shape[-1] == 15 and first["grasp"].shape[-1] == 21
        second = wm.advance(first, action.detach(), context)
        logits_grad, action_grad = torch.autograd.grad(second["pen"][:, :3].sum(), (raw, action))
        for grad in (logits_grad[:, grasp], action_grad):
            assert torch.isfinite(grad).all() and grad.abs().sum() > 0

        # Use repeated targets so every time index can be probed, even if the
        # untrained policy would have dropped the pen during a real trajectory.
        def repeat(key):
            return row[key].detach()[:, None].repeat(1, 32, 1)

        loss = FlattenFullLoss(wm, world.error_floor("cpu"), 32, 4, model.heads.normalize_context)
        targets = repeat("s1").requires_grad_()
        mask = torch.ones(4, 32)
        mask[0, 16:] = 0
        value = loss(row["s"], repeat("a"), repeat("xi"), targets, mask)
        (grad,) = torch.autograd.grad(value, targets)
        assert torch.isfinite(grad).all()
        assert grad[:, :, world.slices["grasp"]].abs().sum(-1)[mask.bool()].gt(0).all()
        assert not grad[~mask.bool()].any()


def test_cube_decoder_restores_legacy_and_bounded_actors():
    cfg = registry.make_env_config(CUBE)
    spec = ImaginedTask(cfg.for_imagined(), "cpu").heads.observation_spec.policy
    actor = cfg.build_policy(AgentCfg(hidden=32, pi_ref_skip=False), spec, 6, 20, None)
    weights = actor.state_dict()
    legacy = {k: v for k, v in weights.items() if k != "dec.residual.limit"}
    x = torch.tensor([-9.0, 0.25, 9.0], requires_grad=True)
    actor.load_state_dict(legacy)
    torch.testing.assert_close(actor.dec[-1](x), x)
    actor.load_state_dict(weights)
    y = actor.dec[-1](x)
    torch.testing.assert_close(y, torch.tanh(x))
    (grad,) = torch.autograd.grad(y.sum(), x)
    assert torch.isfinite(grad).all() and grad[1] > 0


def test_average_export_checks_cadence_and_keeps_latest_norms(tmp_path):
    cfg = dict(task=dict(env=CUBE, algo="supermimic"), seed=42, algo=dict(trainer=dict(ckpt_every=2, iterations=7)))
    (tmp_path / "task_config.yaml").write_text(yaml.safe_dump(cfg))
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    for n in [2, 4, 6, 7]:
        w = torch.tensor([float(n)])
        torch.save(
            dict(
                iteration=n,
                root_seed=42,
                sim_steps=n * 4,
                wall_time=n,
                observation_spec=None,
                goal_frames=1,
                pi={"x": -w},
                pi_avg={"x": w, "obs_norm.mean": w, "goal_norm.mean": w},
            ),
            folder / f"policy_{n:07d}.pt",
        )
    result = read_policy_checkpoint(average_policy(tmp_path))
    assert result["ema_iterations"] == [4, 6, 7]
    torch.testing.assert_close(result["pi"]["x"], torch.tensor([17.0 / 3]))
    for key in ("obs_norm.mean", "goal_norm.mean"):
        torch.testing.assert_close(result["pi"][key], torch.tensor([7.0]))
    assert read_policy_checkpoint(average_policy(tmp_path, end_iteration=7))["ema_iterations"] == [4, 6, 7]
    for step in (0, 3, 8):
        with pytest.raises(ValueError, match="scheduled checkpoint"):
            average_policy(tmp_path, count=1, end_iteration=step)
    (folder / "policy_0000006.pt").unlink()
    with pytest.raises(FileNotFoundError):
        average_policy(tmp_path)
    # A milestone only needs the selected snapshots, even before the run finishes.
    early = read_policy_checkpoint(average_policy(tmp_path, count=1, end_iteration=4))
    assert early["iteration"] == 4 and early["ema_iterations"] == [4]
    torch.testing.assert_close(early["pi"]["x"], torch.tensor([4.0]))
    pair = read_policy_checkpoint(average_policy(tmp_path, count=2, end_iteration=4))
    assert pair["ema_iterations"] == [2, 4]
    torch.testing.assert_close(pair["pi"]["x"], torch.tensor([3.0]))
    torch.testing.assert_close(pair["pi"]["obs_norm.mean"], torch.tensor([4.0]))


@pytest.mark.integration
@pytest.mark.parametrize(("task", "legacy"), [(PEN, False), (PEN, True), (CUBE, False)])
def test_diagnostics_replay_identical_starts_with_external_policy(tmp_path, task, legacy):
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    checkpoint, exported = folder / "policy_0000001.pt", folder / "policy_ema.pt"
    agent = AgentCfg(hidden=32, wm_hidden=32, pi_ref_skip=False)
    (tmp_path / "task_config.yaml").write_text(
        yaml.safe_dump(dict(task=dict(env=task, algo="supermimic"), algo=dict(agent=asdict(agent))))
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        cfg = registry.make_env_config(task)
        if legacy:
            cfg.world_model_context = {}
        model = ImaginedTask(cfg.for_imagined(), "cpu")
        wm = WorldModel(
            model.world_state,
            model.dynamics_context_dim,
            hidden=(32,) * 3,
            structured=agent.wm_structured,
            dt=model.heads.dt,
            action_dim=20,
            probes=model.imagination.dynamics_probes,
            context_indices=model.world_context.dynamics_indices,
        )
        pi = model.build_policy(agent, model.heads.observation_spec.policy, model.heads.goal_dim, 20, None)
        torch.save(dict(iteration=1, wm=wm.state_dict(), pi_avg=pi.state_dict()), checkpoint)
        torch.save(dict(pi=pi.state_dict()), exported)
    options = dict(num_envs=8, horizon=4, windows=2)
    internal = diagnose(checkpoint, **options)
    external = diagnose(checkpoint, exported, **options)
    assert internal["real_rollout_sha256"] == external["real_rollout_sha256"]
    assert internal["transitions_sha256"] == external["transitions_sha256"]
    assert internal["steps"] == external["steps"]
    first, last = internal["steps"][1], internal["steps"][4]
    assert 0 < last["count"] <= first["count"] <= internal["valid_starts"] <= 16
    assert first["action_rmse"] < 5e-5
    assert ("measured_tracking_deg" in last) == (task == PEN)
    with pytest.raises(ValueError, match="numbered"):
        diagnose(exported, **options)


@pytest.mark.integration
def test_pen_world_model_keeps_residuals_and_reads_applied_disturbances():
    with torch.compiler.set_stance("force_eager"):
        cfg = registry.make_env_config(PEN)
        assert not cfg.for_play().world_model_context
        env = registry.resolve(PEN, cfg.for_collection(), sim_device="cpu").make(num_envs=4, seed=421, headless=True)
        state = env.reset()
        model = ImaginedTask(cfg.for_imagined(), "cpu")
        assert state.obs["policy"].shape == (4, 78)
        assert state.obs["goal"].shape == (4, 89)
        assert model.world_context.dynamics_size == 257
        assert model.world_context.size == 301
        wm = WorldModel(
            model.world_state,
            model.dynamics_context_dim,
            hidden=(32, 32),
            action_dim=model.heads.action_dim,
            probes=model.imagination.dynamics_probes,
            context_indices=model.world_context.dynamics_indices,
        )
        # Start two real pulses in the event manager. Its writes include the
        # shaft torque projection, which the unprojected pulse does not.
        events = env._event_manager
        pen = events.terms["pen_disturbance"].dispatch
        tips = events.terms["fingertip_disturbance"].dispatch
        for term in (pen, tips):
            term.active.fill_(True)
            term.time_left.fill_(0.2)
            term.wrench.fill_(0.0001)
        pen.decay.fill_(0.5)
        action = torch.linspace(-1.4, 1.4, 20).repeat(4, 1)
        row = env.snapshot_transition(env.step(action))
        context = model.heads.normalize_context(row["xi"])
        features = wm.inputs(row["s"], row["a"], context)
        assert features.shape == (4, 507)
        start = model.world_state.feature_dim
        torch.testing.assert_close(features[:, start : start + 20], action)
        static = features[:, start + 20 : start + 20 + 257]
        torch.testing.assert_close(static, context[:, model.world_context.slices["physics"]])
        assert not torch.equal(static[0], static[1])
        applied = events._step_buffers["pen_disturbance"]["params['output']"].reshape(4, 6)
        assert applied[:, :3].abs().sum() > 0
        torch.testing.assert_close(features[:, -36:-30], applied)
        torch.testing.assert_close(features[:, -30:], tips.wrench.flatten(1))
        torch.testing.assert_close(row["xi"][:, 0], row["f"].float())
        # The actor can query future wrenches without sampling fresh events.
        world = model.world_state.unpack(row["s"])
        advance = model.imagination.dynamics_probes[-1].fn
        world["control"][:, -1] += 1
        step = advance(world, context)
        torch.testing.assert_close(step[:, :6], applied * 0.5)
        torch.testing.assert_close(step[:, 6:], tips.wrench.flatten(1))
        world["control"][:, -1] += 20
        assert not advance(world, context).any()
