# SPDX-License-Identifier: Apache-2.0
"""Import the apple-grasp right-hand visual skin, never its physics.

Usage: .venv/bin/python scripts/assets/import_hand_visual.py /path/to/apple_grasp
The generated overlay is packaged; playback does not need the source checkout.
"""

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import ASSET_DIR, expanded_hand_scene


def pose(element: ET.Element) -> np.ndarray:
    quat = np.fromstring(element.get("quat", "1 0 0 0"), sep=" ")
    w, x, y, z = quat / np.linalg.norm(quat)
    result = np.eye(4)
    result[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    result[:3, 3] = np.fromstring(element.get("pos", "0 0 0"), sep=" ")
    return result


def quaternion(rotation: np.ndarray) -> np.ndarray:
    """All imported local corrections are small rotations (positive trace)."""
    w = np.sqrt(1 + np.trace(rotation)) / 2
    x = (rotation[2, 1] - rotation[1, 2]) / (4 * w)
    y = (rotation[0, 2] - rotation[2, 0]) / (4 * w)
    z = (rotation[1, 0] - rotation[0, 1]) / (4 * w)
    return np.array([w, x, y, z])


def numbers(values: np.ndarray) -> str:
    return " ".join(f"{v:.12g}" for v in values)


def import_visual(source: Path) -> None:
    apple = ET.parse(source / "scene.xml").getroot()
    target = expanded_hand_scene(ASSET_DIR / "hand2/mjcf/right_with_glove.xml").getroot()
    output = ASSET_DIR / "hand2_visual"
    (output / "meshes").mkdir(parents=True, exist_ok=True)
    (output / "textures").mkdir(exist_ok=True)
    overlay = ET.Element("mujoco", model="apple_hand_visual_only")
    asset = ET.SubElement(overlay, "asset")
    for name in ("hand_alb", "hand_nrm", "hand_arm"):
        element = ET.fromstring(ET.tostring(apple.find(f"asset/texture[@name='{name}']")))
        shutil.copy2(source / "textures" / element.get("file"), output / "textures" / element.get("file"))
        element.set("file", "textures/" + element.get("file"))
        asset.append(element)
    asset.append(ET.fromstring(ET.tostring(apple.find("asset/material[@name='WujiHand2']"))))
    ar = apple.find(".//body[@name='r_wrist']")
    br = target.find(".//body[@name='right_palm_link']")
    # Align the palm frame using the index MCP frame. Independent local
    # corrections preserve the source zero-pose assembly without changing any
    # calibrated target joint or link transform (notably the thumb middle frame).
    alignment = pose(br.find("body[@name='right_finger2_link1']")) @ np.linalg.inv(
        pose(ar.find("body[@name='r_index_finger_proximal']"))
    )

    def add(body: ET.Element, target_name: str, transform: np.ndarray) -> None:
        skin = ET.SubElement(overlay, "body", name=target_name)
        parts = [(body, np.eye(4))]
        parts += [
            (child, pose(child)) for child in body.findall("body") if child.get("name").endswith(("_nail", "_pad"))
        ]
        for part, offset in parts:
            original = part.find("geom")
            mesh_name = original.get("mesh")
            mesh = ET.fromstring(ET.tostring(apple.find(f"asset/mesh[@name='{mesh_name}']")))
            shutil.copy2(source / "meshes" / mesh.get("file"), output / "meshes" / mesh.get("file"))
            mesh.set("file", "meshes/" + mesh.get("file"))
            mesh.set("name", "apple_visual_" + mesh_name)
            asset.append(mesh)
            local = transform @ offset @ pose(original)
            ET.SubElement(
                skin,
                "geom",
                name="apple_visual_" + mesh_name,
                type="mesh",
                mesh=mesh.get("name"),
                material="WujiHand2",
                pos=numbers(local[:3, 3]),
                quat=numbers(quaternion(local[:3, :3])),
                contype="0",
                conaffinity="0",
                density="0",
                mass="0",
                group="1",
            )

    add(ar, "right_palm_link", alignment)
    for i, finger in enumerate(("thumb", "index_finger", "middle_finger", "ring_finger", "pinky"), 1):
        aa, bb = ar, br
        wa, wb = np.eye(4), np.eye(4)
        for j, segment in enumerate(("proximal", "proximal_abd", "middle", "distal"), 1):
            aa = aa.find(f"body[@name='r_{finger}_{segment}']")
            bb = bb.find(f"body[@name='right_finger{i}_link{j}']")
            wa, wb = wa @ pose(aa), wb @ pose(bb)
            add(aa, bb.get("name"), np.linalg.inv(wb) @ alignment @ wa)
    ET.indent(overlay, space="  ")
    (output / "visual.xml").write_text(ET.tostring(overlay, encoding="unicode") + "\n")
    for name in ("LICENSE-wuji-hand", "NOTICE-wuji-hand"):
        shutil.copy2(source / name, output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    import_visual(parser.parse_args().source.resolve())
