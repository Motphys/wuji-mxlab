"""Adaptive sampling lifecycle in the actual training config."""

import pytest
import torch
from motrix_env_core import registry


@pytest.mark.integration
def test_adaptive_training_config_supports_step_and_partial_reset() -> None:
    env = registry.make("wuji-hand2-pen-spin", num_envs=2, seed=1)
    state = env.reset()
    assert env.command_terms["motion"].adaptive
    for _ in range(3):
        state = env.step(torch.zeros(2, 20))
        assert torch.isfinite(state.reward).all()
    env.reset(torch.tensor([1]))
    assert torch.isfinite(env.state.obs.policy).all()
