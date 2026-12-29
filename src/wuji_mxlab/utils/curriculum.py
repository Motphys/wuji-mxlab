# SPDX-License-Identifier: Apache-2.0
"""Resolve curriculum fractions once, keeping short runs free of rounding artifacts."""

import torch


def ramp_bounds(max_common_steps: int, warmup_frac: float, full_frac: float) -> tuple[float, float]:
    if isinstance(warmup_frac, bool) or isinstance(full_frac, bool) or not 0 <= warmup_frac < full_frac <= 1:
        raise ValueError("Expected 0 <= warmup_frac < full_frac <= 1")
    return float(warmup_frac * max_common_steps), float(full_frac * max_common_steps)


def linear_progress(step: torch.Tensor, warmup_steps: float, full_strength_steps: float) -> torch.Tensor:
    """Count actual control steps, independent of rollout length and lane count."""
    if not full_strength_steps:
        return torch.ones_like(step, dtype=torch.float32)
    return ((step - warmup_steps) / (full_strength_steps - warmup_steps)).clamp(0.0, 1.0)
