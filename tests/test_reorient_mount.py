"""Hand2 mount reset, verified against independent world-axis FK on the real backend."""

import pytest
import torch
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.sim.selection.link import LinkSelector

from wuji_mxlab.tasks.reorient.reorient_env_cfg import make_reorient_cfg


@pytest.mark.integration
def test_mount_pitch_rotates_subtree_about_world_y_only_on_reset_rows() -> None:
    cfg = make_reorient_cfg()
    # Keep identical joint angles so the fingertip is a rigid FK witness too.
    hand = cfg.events["hand"].params
    hand["offset_upper"] = hand["offset_lower"]
    cfg.events["cube"].params["position_noise"] = 0.0
    links = LinkSelector(
        entity=None, names=("right_mount", "right_palm_link", "right_wrist_tag_frame", "right_finger1_link4", "cube")
    )
    play = ManagerEnv(cfg.for_play(), num_envs=4, seed=12)
    play.reset()
    nominal = play.sim.compile_reads({"xyz": links.position})
    nominal.execute()
    base = nominal["xyz"].clone()
    torch.testing.assert_close(base, base[:1].expand_as(base))
    ids = torch.tensor([3, 1])
    play.reset(ids)
    nominal.execute()
    torch.testing.assert_close(nominal["xyz"], base)

    env = ManagerEnv(cfg, num_envs=4, seed=12)
    env.reset()
    reads = env.sim.compile_reads({"xyz": links.position})
    reads.execute()
    previous = reads["xyz"].clone()
    pivot = base[:, :1]
    offsets = base[:, 1:4] - pivot
    for _ in range(2):
        env.reset(ids)
        reads.execute()
        xyz = reads["xyz"]
        torch.testing.assert_close(xyz[[0, 2]], previous[[0, 2]], atol=0, rtol=0)
        assert (xyz[ids, 1] != previous[ids, 1]).any(-1).all()
        torch.testing.assert_close(xyz[:, [0, 4]], base[:, [0, 4]], atol=1e-6, rtol=0)
        # Infer pitch from the palm and check every other FK point independently.
        palm = xyz[:, 1] - pivot[:, 0]
        pitch = torch.atan2(torch.linalg.cross(offsets[:, 0], palm)[:, 1], (offsets[:, 0, ::2] * palm[:, ::2]).sum(-1))
        assert -0.4 <= pitch.min() < pitch.max() <= 0.1
        c, s = pitch.cos()[:, None], pitch.sin()[:, None]
        x, y, z = offsets.unbind(-1)
        expected = pivot + torch.stack((c * x + s * z, y, c * z - s * x), dim=-1)
        torch.testing.assert_close(xyz[:, 1:4], expected, atol=1e-6, rtol=0)
        previous = xyz.clone()
    env.step(torch.zeros(4, 20))
    reads.execute()
    torch.testing.assert_close(reads["xyz"][:, :3], previous[:, :3], atol=1e-6, rtol=0)
