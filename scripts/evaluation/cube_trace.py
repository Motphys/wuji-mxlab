# SPDX-License-Identifier: Apache-2.0
"""Opt-in control endpoint snapshots shared by both fixed-case evaluators."""

from pathlib import Path

import numpy as np
import torch


class CubeTrace:
    def __init__(self) -> None:
        self.frames: list[dict[str, torch.Tensor]] = []

    def record(self, **values: torch.Tensor) -> None:
        self.frames.append({k: v.detach().clone() for k, v in values.items()})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, **{k: torch.stack([frame[k] for frame in self.frames]).cpu().numpy() for k in self.frames[0]}
        )
