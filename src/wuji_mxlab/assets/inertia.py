"""Link-local COM inertia conversion for MotrixSim principal-frame writes."""

import torch
from motrix_env_core.math.rotation import mat_to_quat


def principal_frame(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return principal moments and a right-handed principal-to-link xyzw rotation."""
    moments, axes = torch.linalg.eigh(matrix)
    x, y, _ = axes.unbind(-1)
    return moments, mat_to_quat(torch.stack((x, y, torch.linalg.cross(x, y)), dim=-1))
