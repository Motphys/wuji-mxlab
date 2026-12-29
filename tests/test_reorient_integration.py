"""Real backend lifecycle acceptance, separate from fast numerical tests."""

import pytest
import torch
from motrix_env_core import registry


@pytest.mark.integration
def test_registered_scene_rollout_and_partial_reset() -> None:
    env = registry.make("wuji-hand2-reorient", num_envs=4, seed=1)
    env.reset()
    assert env.state.obs.policy.shape == (4, 69)
    assert env.state.obs.value.shape == (4, env.observation_spec.value.space.shape[0])
    assert env.state.obs.value.shape[-1] > env.state.obs.policy.shape[-1]
    for _ in range(100):
        state = env.step(torch.zeros(4, 20))
        assert torch.isfinite(state.obs.policy).all()
        assert torch.isfinite(state.obs.value).all()
        assert torch.isfinite(state.reward).all()
    env.reset(torch.tensor([3, 1]))
    assert torch.isfinite(env.state.obs.policy).all()
