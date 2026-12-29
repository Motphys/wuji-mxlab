# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Pen scene sensor and contact-geometry declarations."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import combinations

from motrix_env_core.config import configclass
from motrix_env_core.config.scene.base import SceneSensorsCfg
from motrix_env_core.config.scene.sensor import ActuatorForceSensorCfg

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import HAND_CONTACT_GEOMS as PEN_CONTACT_GEOMS
from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES

ACTUATOR_NAMES = tuple((f"{joint}_actuator" for joint in JOINT_NAMES))


FORCE_SENSOR_NAMES = tuple((f"pen_force_{name}" for name in ACTUATOR_NAMES))


# Match source primary finger geoms against every hand collider. Exclude only
# secondary-secondary pairs; each reward primary still has exactly 40 others.
SELF_CONTACT_PRIMARY_GEOMS = frozenset(
    f"right_finger{finger}_{part}_col"
    for finger in range(1, 6)
    for part in ("link1", "link2", "link3", "link4", "tip_sensor")
)
SELF_CONTACT_PAIRS = tuple(
    pair for pair in combinations(PEN_CONTACT_GEOMS, 2) if any(geom in SELF_CONTACT_PRIMARY_GEOMS for geom in pair)
)


@configclass
class PenEffortSensorsCfg(SceneSensorsCfg):
    forces: dict[str, ActuatorForceSensorCfg]

    def items(self) -> Iterator[tuple[str, ActuatorForceSensorCfg]]:
        yield from self.forces.items()
