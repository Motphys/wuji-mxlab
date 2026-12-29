"""Actual actuator force and source runtime raw-square reward regression."""

from types import SimpleNamespace

import pytest
import torch
from motrix_env_core import registry
from motrix_env_core.sim.read import SensorValuesQuery
from motrix_env_core.sim.selection.sensor import SensorSelector

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES
from wuji_mxlab.tasks.reorient.mdp.rewards import torque_penalty


def test_torque_reward_raw_square_matches_source_fallback_and_is_pure() -> None:
    force = torch.tensor([[1.0, -2.0], [0.0, 0.5]])
    ctx = SimpleNamespace(sim={"actuator_force": force})
    expected = torch.tensor([5.0, 0.25])
    torch.testing.assert_close(torque_penalty(ctx, actuator_force=force), expected)
    torch.testing.assert_close(torque_penalty(ctx, actuator_force=force), expected)
    torch.testing.assert_close(force, torch.tensor([[1.0, -2.0], [0.0, 0.5]]))


@pytest.mark.integration
def test_cube_force_sensors_feed_weighted_torque_reward() -> None:
    env = registry.make("wuji-hand2-reorient", num_envs=4, seed=42)
    env.reset()
    state = env.step(torch.ones(4, 20))

    reads = env.sim.compile_reads(
        {
            "force": SensorValuesQuery(
                selection=SensorSelector(names=tuple((f"force_{name}_actuator" for name in JOINT_NAMES)))
            )
        }
    )
    reads.execute()
    force = reads.view("force")
    assert force.shape == (4, 20)
    assert torch.isfinite(force).all() and force.abs().max() > 0
    cfg = env.cfg.rewards["torque"]
    term = cfg(None)
    ctx = SimpleNamespace()
    raw = term.dispatch(ctx, *term.args, actuator_force=force)
    assert (raw >= 0).all()
    torch.testing.assert_close(state.reward_terms["torque"], raw * cfg.weight * env.cfg.ctrl_dt)
