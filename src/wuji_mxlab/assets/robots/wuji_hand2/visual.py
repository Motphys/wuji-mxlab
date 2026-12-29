# SPDX-License-Identifier: Apache-2.0
"""Apple-grasp visual skin attached to the existing calibrated hand links."""

import copy
import xml.etree.ElementTree as ET

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import ASSET_DIR

HAND_VISUAL = ASSET_DIR / "hand2_visual"


def apply_hand_visual(root: ET.Element) -> None:
    """Replace only render geoms; keep the source articulated physics intact.

    Collision geometry is kept in the normally hidden diagnostic group 3.
    Every link already has an explicit inertial, and added meshes have zero
    mass/density and collision masks. The standalone training XML is untouched.
    """
    overlay = ET.parse(HAND_VISUAL / "visual.xml").getroot()
    asset = root.find("asset")
    for source in overlay.find("asset"):
        existing = asset.find(f"{source.tag}[@name='{source.get('name')}']")
        if existing is not None:
            asset.remove(existing)
        element = copy.deepcopy(source)
        if "file" in element.attrib:
            element.set("file", str(HAND_VISUAL / element.get("file")))
        asset.append(element)
    palm = root.find(".//body[@name='right_palm_link']")
    for body in palm.iter("body"):
        for geom in list(body.findall("geom")):
            if geom.get("group") == "1":
                # There is no apple mount mesh; retain its nonphysical visual.
                if body.get("name") != "right_mount":
                    body.remove(geom)
            elif geom.get("group") == "2":
                geom.set("group", "3")
    for skin in overlay.findall("body"):
        target = palm if skin.get("name") == "right_palm_link" else palm.find(f".//body[@name='{skin.get('name')}']")
        for geom in skin:
            target.append(copy.deepcopy(geom))
