"""Saved APPO policies restore deterministic inference and frozen statistics."""

from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import yaml
from motrix_rl_appo.config import NetworkCfg
from motrix_rl_appo.networks import build_actor

from wuji_mxlab.utils.play_runner import load_actor


@pytest.mark.parametrize("normalize", [False, True])
def test_appo_checkpoint_restores_deterministic_policy(tmp_path: Path, normalize: bool) -> None:
    network = NetworkCfg(hidden_dims=[16], normalize_observations=normalize)
    config = {
        "task": {"env": "wuji-hand2-reorient", "algo": "appo"},
        "algo": {"actor": asdict(network)},
    }
    (tmp_path / "task_config.yaml").write_text(yaml.safe_dump(config))
    expected = build_actor(network, 3, 2).eval()
    observations = torch.tensor([[5.0, -2.0, 4.0], [-1.0, 8.0, 2.0]])
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"learner": {"actor": expected.state_dict()}}, checkpoint)
    policy = load_actor(checkpoint, None, 3, 2, "checkpoint", "wuji-hand2-reorient")
    assert policy is not None
    assert not policy.training
    with torch.no_grad():
        actions = expected.mean(observations)
        torch.testing.assert_close(policy.mean(observations), actions)
        torch.testing.assert_close(policy.mean(observations), actions)
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(policy.state_dict()[key], value)


def test_policy_dispatch_rejects_unsupported_saved_algorithm(tmp_path: Path) -> None:
    config_path = tmp_path / "task_config.yaml"
    config_path.write_text(yaml.safe_dump({"task": {"env": "wuji-hand2-reorient", "algo": "skrl.ppo"}}))
    with pytest.raises(ValueError, match="Unsupported evaluation algorithm"):
        load_actor(None, config_path, 3, 2, "untrained", "wuji-hand2-reorient")


def test_policy_loading_requires_matching_task(tmp_path: Path) -> None:
    config_path = tmp_path / "task_config.yaml"
    config_path.write_text(yaml.safe_dump({"task": {"env": "wuji-hand2-pen-spin", "algo": "appo"}}))
    with pytest.raises(ValueError, match="does not match"):
        load_actor(None, config_path, 3, 2, "untrained", "wuji-hand2-reorient")


def test_untrained_appo_and_zero_modes(tmp_path: Path) -> None:
    config_path = tmp_path / "task_config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "task": {"env": "wuji-hand2-reorient", "algo": "appo"},
                "algo": {"actor": asdict(NetworkCfg(hidden_dims=[16]))},
            }
        )
    )
    policy = load_actor(None, config_path, 3, 2, "untrained", "wuji-hand2-reorient")
    assert policy is not None
    assert policy.mean(torch.ones(4, 3)).shape == (4, 2)
    assert load_actor(None, None, 3, 2, "zero", "wuji-hand2-reorient") is None
