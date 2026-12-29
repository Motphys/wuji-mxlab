"""Camera delayed outputs survive history wraparound and partial reset."""

import pytest
import torch
from test_pen_terms import pose_inputs, setup

from wuji_mxlab.tasks.pen_spin.mdp.observations import ObjectPoseCameraCfg
from wuji_mxlab.tasks.pen_spin.motion import axis_points


@pytest.mark.parametrize("lag,dropout", [(0, 0.0), (2, 0.0), (1, 1.0)])
def test_delayed_camera_matches_chronological_history(lag: int, dropout: float) -> None:
    build, ctx = setup()
    camera = ObjectPoseCameraCfg(
        bias_position_m=(0.0, 0.0),
        bias_orientation_rad=(0.0, 0.0),
        noise_position_m=(0.0, 0.0),
        noise_orientation_rad=(0.0, 0.0),
        lag_ticks=(lag, lag),
        dropout_enter_prob=dropout,
        dropout_continue_prob=1.0,
        dropout_max_ticks=3,
    )(build).dispatch
    sim = pose_inputs()
    ids = torch.arange(2)
    camera.reset(ctx, ids)
    compiled = torch.compile(camera.compute, backend="eager", fullgraph=True)
    compiled(ctx, **sim)
    initial = torch.cat((sim["object_pos"], sim["object_quat"]), -1)
    chronological = [initial.clone() for _ in range(camera.history.shape[1])]
    history = camera.history
    for step in range(16):
        if step == 7:
            other = camera.history[1].clone()
            sim["object_pos"][0] = initial[0, :3]
            reset_ids = torch.tensor([0])
            camera.reset(ctx, reset_ids)
            torch.testing.assert_close(camera.history[1], other)
            first = compiled(ctx, **sim)
            chronological = [torch.cat((sim["object_pos"], sim["object_quat"]), -1), *chronological[:-1]]
            torch.testing.assert_close(camera.history[1, 1:], other[:-1])
            torch.testing.assert_close(
                first[0], axis_points(initial[0], camera.radius, bounded_scale_m=camera.bounded_scale_m).flatten()
            )
            assert not camera.holding[0] and camera.length[0] == 1
        sim["object_pos"][:, 0] = (step + 1) * 0.01
        # setup uses an identity palm transform and zero measurement noise.
        pose = torch.cat((sim["object_pos"], sim["object_quat"]), -1).clone()
        chronological = [pose, *chronological[:-1]]
        observed = compiled(ctx, **sim)
        assert (camera.age < camera.length).all()
        expected_pose = torch.stack(chronological, 1).gather(1, camera.age[:, None, None].expand(-1, 1, 7)).squeeze(1)
        torch.testing.assert_close(
            observed,
            axis_points(expected_pose, camera.radius, bounded_scale_m=camera.bounded_scale_m).flatten(1),
        )
        assert camera.history is history
