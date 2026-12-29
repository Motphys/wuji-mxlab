"""Geometry stays traceable in dynamic reset graphs; validate static inputs at build."""

import pytest
import torch

from wuji_mxlab.tasks.pen_spin.mdp.observations import ObjectPoseCameraCfg
from wuji_mxlab.tasks.pen_spin.motion import axis_points


def test_axis_points_dynamic_fullgraph_static_geometry() -> None:
    # math.isfinite on a dynamic float used to break the enclosing reset loop.
    compiled = torch.compile(axis_points, backend="eager", dynamic=True, fullgraph=True)
    for count in (3, 1, 2):
        pose = torch.zeros(count, 7)
        pose[:, 0] = torch.arange(count) * 0.03
        pose[:, 6] = 1
        actual = compiled(pose, 0.1, bounded_scale_m=0.15)
        expected = axis_points(pose, 0.1, bounded_scale_m=0.15)
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "field,value",
    [("radius", 0.0), ("radius", float("nan")), ("bounded_scale_m", float("inf")), ("bounded_scale_m", -0.1)],
)
def test_camera_geometry_validated_before_execution(field: str, value: float) -> None:
    # Invalid geometry fails during assembly, before numerical execution.
    with pytest.raises(ValueError, match="radius/scale"):
        ObjectPoseCameraCfg(**{field: value})(None)
