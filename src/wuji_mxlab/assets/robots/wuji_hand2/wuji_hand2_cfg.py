"""Typed static task inputs loaded from the packaged asset manifest."""

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

ASSET_DIR = Path(__file__).resolve().parents[2]
JOINT_NAMES = tuple(f"right_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5))
LINK_NAMES = ("right_palm_link",) + tuple(f"right_finger{f}_link{j}" for f in range(1, 6) for j in range(1, 5))


@dataclass(frozen=True)
class HandModel:
    joint_names: tuple[str, ...]
    actuator_names: tuple[str, ...]
    default_joint_pos: tuple[float, ...]
    lower_limits: tuple[float, ...]
    upper_limits: tuple[float, ...]


def load_hand_model() -> HandModel:
    """Resolve joint order and soft limits once, not in the control loop."""
    data = json.loads((ASSET_DIR / "metadata.json").read_text())
    limits = data["joint_limits"]
    factor = data["soft_joint_pos_limit_factor"]
    mid = [(lo + hi) / 2.0 for lo, hi in limits]
    half = [(hi - lo) * factor / 2.0 for lo, hi in limits]
    return HandModel(
        tuple(data["joint_names"]),
        tuple(data["actuator_names"]),
        tuple(data["default_joint_pos"]),
        tuple(m - h for m, h in zip(mid, half, strict=True)),
        tuple(m + h for m, h in zip(mid, half, strict=True)),
    )


# Both tasks scale link1–3; only PenSpin disables link1 collision.
HAND_CAPSULE_GEOMS = tuple(f"right_finger{finger}_link{link}_col" for finger in range(1, 6) for link in range(1, 4))


HAND_CONTACT_GEOMS = ("right_palm_collision",) + tuple(
    (
        f"right_finger{finger}_{part}_col"
        for finger in range(1, 6)
        for part in ("link1", "link2", "link3", "link4", "tip_sensor")
    )
)


# The thumb has no link2 cover in the vendor glove model.
HAND_COVER_GEOMS = tuple(
    f"right_finger{finger}_link{link}_cover_col"
    for finger in range(1, 6)
    for link in range(1, 4)
    if (finger, link) != (1, 2)
) + ("right_palm_cover_hull_col",)

HAND_PAD_GEOMS = tuple(f"right_finger{finger}_tip_sensor_col" for finger in range(1, 6))

HAND_CONTACT_GEOMS += HAND_COVER_GEOMS


def expanded_hand_scene(source: Path) -> ET.ElementTree:
    """Inline the packaged MJCF fragments before relocating a render-only scene."""
    tree = ET.parse(source)
    for parent in tree.iter():
        for index, child in reversed(list(enumerate(parent))):
            if child.tag == "include":
                fragment = ET.parse(source.parent / child.attrib["file"]).getroot()
                parent[index : index + 1] = list(fragment)
    return tree
