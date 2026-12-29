# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Hand2 contact and fingertip-velocity scene sensor declarations."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from motrix_env_core.config import configclass
from motrix_env_core.config.scene import (
    ContactReportField,
    ContactSensorCfg,
    ContactSensorReduce,
    FrameObjectKind,
    FrameSensorCfg,
    FrameSensorType,
    SceneSensorCfg,
    SceneSensorsCfg,
)
from motrix_env_core.sim.read import SensorValuesQuery
from motrix_env_core.sim.selection.sensor import SensorSelector

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import HAND_CONTACT_GEOMS

GEOMS = HAND_CONTACT_GEOMS
TIP_GEOMS = tuple(name for name in GEOMS if name.endswith(("_link4_col", "_tip_sensor_col")))
DISTAL_GEOMS = tuple(name for name in GEOMS if name in TIP_GEOMS or "_link3_" in name)
PALM_GEOMS = tuple(name for name in GEOMS if name not in DISTAL_GEOMS)


def _tips(metadata: Mapping[str, Any]) -> tuple[str, ...]:
    tips = tuple(metadata["tip_names"])
    if tips != tuple(f"right_finger{f}_tip" for f in range(1, 6)):
        raise ValueError("Hand2 contacts require five finger-ordered tip sites")
    return tips


def _sensor_name(geom: str) -> str:
    return f"reorient_contact_{geom}"


def build_contact_sensors(metadata: Mapping[str, Any]) -> tuple[tuple[str, SceneSensorCfg], ...]:
    """Named sensor declarations suitable for Hand2ContactSensorsCfg.

    Found-only sensors have exactly one scalar per geom, avoiding assumptions
    about mixed force/found packing. Frame sensors query actual TIP SITE velocity
    including the angular-velocity lever arm, not the parent link origin.
    """
    tips = _tips(metadata)
    cube = str(metadata.get("cube_geom_name", "cube"))
    contacts = tuple(
        (
            (
                _sensor_name(geom),
                ContactSensorCfg(
                    geom1=geom, geom2=cube, num=1, data=[ContactReportField.found], reduce=ContactSensorReduce.mindist
                ),
            )
            for geom in GEOMS
        )
    )
    velocities = tuple(
        (
            (
                f"reorient_velocity_{tip}",
                FrameSensorCfg(
                    object_type=FrameObjectKind.site, object_name=tip, sensor_type=FrameSensorType.framelinvel
                ),
            )
            for tip in tips
        )
    )
    return contacts + velocities


@configclass
class Hand2ContactSensorsCfg(SceneSensorsCfg):
    """Field-registry adapter; pass dict(build_contact_sensors(metadata))."""

    contacts: dict[str, SceneSensorCfg] = {}

    def items(self) -> Iterator[tuple[str, SceneSensorCfg]]:
        yield from self.contacts.items()


def contact_found(geoms: tuple[str, ...]) -> SensorValuesQuery:
    return SensorSelector(names=tuple(_sensor_name(geom) for geom in geoms)).values
