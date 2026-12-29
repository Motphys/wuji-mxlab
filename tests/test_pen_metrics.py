"""Training diagnostics protect denominators and pre-reset transition lifetime."""

import pytest
import torch
from motrix_env_core.array.env import ArrayEnvState, EnvObs
from motrix_env_core.manager.context import ManagerContext
from test_pen_state import motion, runtime

from wuji_mxlab.tasks.pen_spin.mdp.metrics import tracking_metrics


def tracking_context() -> tuple[ManagerContext, dict[str, torch.Tensor]]:
    command = motion(first_frame_hold_prob=0.0)
    # Use an identity reference so expected SI errors are independent of assets.
    command.object_pose.zero_()
    command.object_pose[:, 6] = 1
    return runtime(command), command.sim


def reduced(metrics: dict[str, torch.Tensor]) -> dict[str, float]:
    n = 3
    return ArrayEnvState(
        obs=EnvObs({"policy": torch.zeros(n, 1)}),
        reward=torch.zeros(n),
        terminated=torch.zeros(n, dtype=torch.bool),
        truncated=torch.zeros(n, dtype=torch.bool),
        episode_steps=torch.zeros(n, dtype=torch.long),
        metrics=metrics,
    ).process_metrics()


def test_tracking_si_units_valid_denominator_and_reset_lifetime() -> None:
    ctx, sim = tracking_context()
    sim["object_pos"][:, 0] = torch.tensor([0.03, 0.05, float("nan")])
    # Z-axis 90 degree rotation: shaft error ignores axial roll, but not yaw.
    sim["object_quat"][:] = torch.tensor([0.0, 0.0, 2**-0.5, 2**-0.5])
    torch.compile(tracking_metrics, backend="eager", fullgraph=True)(ctx, **sim)
    result = reduced(ctx.metrics)
    assert result["pen/step_position_m"] == pytest.approx(0.04)
    assert result["pen/step_shaft_rad"] == pytest.approx(torch.pi / 2)
    assert result["pen/step_tracking_invalid_fraction"] == pytest.approx(1 / 3)
    before = {name: ctx.metrics[name].clone() for name in ctx.metrics if name.startswith("pen/step_")}
    ctx.commands["motion"].reset(ctx, torch.tensor([2]), torch.tensor([True]))
    for name, value in before.items():
        torch.testing.assert_close(ctx.metrics[name], value)
    # All-invalid batches export zero errors and 100% invalid, never NaN.
    ctx.sim_failed.fill_(True)
    tracking_metrics(ctx, **sim)
    result = reduced(ctx.metrics)
    assert all(torch.isfinite(ctx.metrics[name]).all() for name in before)
    assert result["pen/step_position_m"] == 0
    assert result["pen/step_tracking_invalid_fraction"] == 1


@pytest.mark.integration
def test_engine_failure_excludes_failed_lane_from_tracking_and_reward() -> None:
    from motrix_env_core.manager.env import ManagerEnv

    from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import make_pen_cfg

    class FailedLaneEnv(ManagerEnv):
        inject_failure: bool = False

        def physics_step(self) -> None:
            super().physics_step()
            if self.inject_failure:
                # Simulate the backend reporting an error, not a corrupted read snapshot.
                self.engine_error_codes[0] = 2

    cfg = make_pen_cfg().for_play()
    cfg.terminations.pop("position")
    cfg.terminations.pop("shaft")
    env = FailedLaneEnv(cfg, num_envs=2, seed=42, headless=True)
    env.reset()
    env.inject_failure = True
    state = env.step(torch.zeros(2, 20))
    values = state.process_metrics()
    assert state.terminated.tolist() == [True, False]
    assert state.reward[0] == 0
    assert state.reward[1] > 0
    assert torch.isfinite(state.reward).all()
    for reward in state.reward_terms.values():
        assert reward[0] == 0
        assert torch.isfinite(reward).all()
    assert torch.isfinite(state.obs.policy).all()
    assert torch.isfinite(state.obs.value).all()
    charge = env._reward_manager.terms["overcurrent"].dispatch.charge
    assert torch.isfinite(charge).all()
    assert not charge[0].any()
    assert values["pen/step_tracking_invalid_fraction"] == 0.5
    assert all(torch.isfinite(value).all() for value in state.metrics.values())
