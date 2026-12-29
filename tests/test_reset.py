"""Compact reset rows and rotation validity, independent of the simulator."""

from types import SimpleNamespace

import torch

from wuji_mxlab.tasks.reorient.mdp.events import reset_cube, reset_hand


class UniformSource:
    def uniform(self, shape: tuple[int, ...], *, device: torch.device) -> torch.Tensor:
        return torch.full(shape, 0.5, device=device)


def test_hand_reset_writes_compact_rows_for_noncontiguous_ids() -> None:
    ctx = SimpleNamespace(rand=UniformSource())
    ids = torch.tensor([7, 2])
    writes = {"position": torch.empty(2, 3), "velocity": torch.ones(2, 3)}
    reset_hand(
        ctx,
        ids,
        torch.tensor([0.0, 1.0, 2.0]),
        torch.tensor([-1.0, -1.0, -1.0]),
        torch.tensor([1.0, 1.0, 1.0]),
        torch.zeros(3),
        torch.zeros(3),
        sim_writes=writes,
    )
    torch.testing.assert_close(writes["position"], torch.tensor([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]]))
    assert torch.count_nonzero(writes["velocity"]) == 0


def test_cube_reset_outputs_unit_quaternion_and_zero_velocities() -> None:
    ctx = SimpleNamespace(rand=UniformSource())
    ids = torch.tensor([7, 2])
    writes = {
        "position": torch.empty(2, 1, 3),
        "rotation": torch.empty(2, 1, 4),
        "linear_velocity": torch.ones(2, 1, 3),
        "angular_velocity": torch.ones(2, 1, 3),
    }
    spawn = torch.tensor([0.0, 0.0, 0.5])
    reset_cube(ctx, ids, spawn, 0.01, sim_writes=writes)
    torch.testing.assert_close(writes["position"][:, 0], spawn.expand(2, 3))
    torch.testing.assert_close(writes["rotation"].norm(dim=-1), torch.ones(2, 1))
    assert torch.count_nonzero(writes["linear_velocity"]) == 0
    assert torch.count_nonzero(writes["angular_velocity"]) == 0
