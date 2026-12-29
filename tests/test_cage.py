"""Escape counters belong to transition state, not reward evaluation."""

from types import SimpleNamespace

import torch
from motrix_env_core.manager.context import BuildContext

from wuji_mxlab.tasks.reorient.mdp.cage import CageStateCfg, palm_bounds, reset_cage, update_cage
from wuji_mxlab.tasks.reorient.mdp.rewards import cage_penalty
from wuji_mxlab.tasks.reorient.mdp.terminations import cage_drop


def test_batched_bounds_match_axis_reduction() -> None:
    generator = torch.Generator().manual_seed(42)
    points = torch.randn(37, 21, 3, generator=generator)
    lower, upper = torch.compile(palm_bounds, backend="eager", fullgraph=True)(points)
    torch.testing.assert_close(lower, points.amin(dim=1), rtol=0, atol=0)
    torch.testing.assert_close(upper, points.amax(dim=1), rtol=0, atol=0)


def test_cage_decay_drop_and_partial_reset() -> None:
    cage = CageStateCfg(max_outside_steps=2)(BuildContext(cfg=None, actions={}, commands={}, num_envs=3, seed=1))
    sim = {
        "palm_pos": torch.zeros(3, 3),
        "palm_quat": torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(3, 4),
        "hand_pos": torch.tensor([[[-0.1, -0.1, -0.1], [0.1, 0.1, 0.1]]]).expand(3, 2, 3).clone(),
        "object_pos": torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    }
    ctx = SimpleNamespace(shared={"cage": cage})
    ids = torch.arange(3)
    update_cage(ctx, ids, **sim)
    assert not cage_drop(ctx).any()
    torch.testing.assert_close(cage_penalty(ctx), torch.tensor([2.0, 0.0, 2.0]))
    update_cage(ctx, ids, **sim)
    torch.testing.assert_close(cage_drop(ctx), torch.tensor([True, False, True]))
    torch.testing.assert_close(cage_penalty(ctx), torch.tensor([4.0, 0.0, 4.0]))
    torch.testing.assert_close(cage.counter, torch.tensor([2.0, 0.0, 2.0]))
    reset_cage(ctx, torch.tensor([2, 1]))
    torch.testing.assert_close(cage.counter, torch.tensor([2.0, 0.0, 0.0]))
    torch.testing.assert_close(cage.outside, torch.tensor([True, False, False]))
    sim["object_pos"].zero_()
    update_cage(ctx, ids, **sim)
    torch.testing.assert_close(cage.counter, torch.tensor([1.5, 0.0, 0.0]))
    assert not cage_drop(ctx).any()
    assert not cage_penalty(ctx).any()
    # Trials without cage termination continue accruing a bounded penalty.
    sim["object_pos"][0, 0] = 1.0
    for _ in range(5):
        update_cage(ctx, ids, **sim)
    torch.testing.assert_close(cage_penalty(ctx), torch.tensor([6.0, 0.0, 0.0]))


def test_cage_drop_reaches_configured_threshold_before_saturation() -> None:
    build = BuildContext(cfg=None, actions={}, commands={}, num_envs=1, seed=1)
    ids = torch.arange(1)
    sim = {
        "palm_pos": torch.zeros(1, 3),
        "palm_quat": torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        "hand_pos": torch.zeros(1, 1, 3),
        "object_pos": torch.tensor([[1.0, 0.0, 0.0]]),
    }
    for threshold in (25, 38):
        cage = CageStateCfg(max_outside_steps=threshold)(build)
        ctx = SimpleNamespace(shared={"cage": cage})
        for _ in range(threshold - 1):
            update_cage(ctx, ids, **sim)
        assert not cage_drop(ctx).item()
        update_cage(ctx, ids, **sim)
        assert cage_drop(ctx).item()
        for _ in range(threshold):
            update_cage(ctx, ids, **sim)
        assert cage_penalty(ctx).item() == 6.0
