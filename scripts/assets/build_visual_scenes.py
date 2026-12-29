#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Derive original and studio playback MJCFs from the two unmodified upstream snapshots."""

import argparse
import copy
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

from wuji_mxlab.assets.robots.wuji_hand2.visual import apply_hand_visual
from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import ASSET_DIR

VISUAL_ASSETS = ASSET_DIR / "visual"
# Outward normal, texture and in-face UV basis. Cross(u,v)=n.
FACES = (
    ((1, 0, 0), "RIGHT_purple", (0, 1, 0), (0, 0, 1)),
    ((-1, 0, 0), "LEFT_blue", (0, -1, 0), (0, 0, 1)),
    ((0, 1, 0), "TOP_red", (-1, 0, 0), (0, 0, 1)),
    ((0, -1, 0), "BOTTOM_cyan", (1, 0, 0), (0, 0, 1)),
    ((0, 0, 1), "FRONT_green", (1, 0, 0), (0, 1, 0)),
    ((0, 0, -1), "BACK_black", (-1, 0, 0), (0, 1, 0)),
)


def _add_cube_visual(root: ET.Element, *, enhanced: bool) -> None:
    asset = root.find("asset")
    for mat in asset.findall("material") if enhanced else ():
        silver = mat.get("name") == "metal_silver"
        mat.set("metallic", ".82" if silver else ".0")
        mat.set("roughness", ".28" if silver else ".62")
        mat.set("reflectance", ".35" if silver else ".12")
    world = root.find("worldbody")
    cube = world.find("body[@name='cube']")
    old_visual = cube.find("geom[@name='cube_visual']")
    if old_visual is not None:
        cube.remove(old_visual)
    # Six 2D textures avoid unsupported six-file cube texture attributes.
    for normal, filename, u, v in FACES:
        name = "visual_" + filename
        ET.SubElement(
            asset, "texture", name=name, type="2d", file=str(VISUAL_ASSETS / (filename + ".png")), colorspace="sRGB"
        )
        ET.SubElement(
            asset,
            "material",
            name=name,
            texture=name,
            rgba="1 1 1 1",
            metallic="0",
            roughness=".6",
            reflectance=".08",
            both_side="true",
        )
        # A very thin closed slab is supported by mesh compilation, has explicit
        # UVs, and is render-only. Front is +normal at original box surface.
        h = 0.027025
        vertices = []
        for depth in (h, h - 0.00001):
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                vertices.extend(depth * normal[i] + 0.027 * a * u[i] + 0.027 * b * v[i] for i in range(3))
        ET.SubElement(
            asset,
            "mesh",
            name=name,
            vertex=" ".join(map(str, vertices)),
            texcoord="0 0 1 0 1 1 0 1 0 0 1 0 1 1 0 1",
            face="0 1 2 0 2 3 4 6 5 4 7 6 0 4 5 0 5 1 1 5 6 1 6 2 2 6 7 2 7 3 3 7 4 3 4 0",
        )

    def faces(parent: ET.Element, prefix: str) -> None:
        for _, filename, _, _ in FACES:
            name = "visual_" + filename
            ET.SubElement(
                parent,
                "geom",
                name=prefix + filename,
                type="mesh",
                mesh=name,
                material=name,
                density="0",
                contype="0",
                conaffinity="0",
                group="1",
            )

    faces(cube, "cube_face_")
    ghost = ET.SubElement(world, "body", name="reference_cube", mocap="true", pos="-.108 .0072 .7116")
    faces(ghost, "reference_face_")


def _add_studio(root: ET.Element) -> None:
    """Shared HDR, PBR lighting and nonphysical ground for playback scenes."""
    asset = root.find("asset")
    world = root.find("worldbody")
    ET.SubElement(
        asset,
        "texture",
        name="studio_workshop_hdr",
        type="envhdr",
        colorspace="linear",
        file=str(VISUAL_ASSETS / "university_workshop_2k.hdr"),
    )
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "map", envmapintensity="500")
    ET.SubElement(visual, "quality", shadowsize="2048")
    ET.SubElement(visual, "headlight", active="1", ambient=".08 .08 .08", diffuse=".15 .15 .15", specular=".1 .1 .1")
    ET.SubElement(
        visual,
        "ssgi",
        active="true",
        resolutionscale="2",
        raycount="4",
        stepcount="8",
        thickness=".03",
        intensity="1",
        gidenoiseoffset="2",
        rraycount="4",
        rdenoiseoffset="2",
        roughnessthreshold=".45",
    )
    ET.SubElement(visual, "tonemapping", method="aces")
    # PBR lights require physical-scale intensities, not Phong-style unit values.
    # apple_grasp uses a 54k-candela spot plus HDR environment lighting.
    ET.SubElement(
        world,
        "light",
        name="studio_sun",
        type="directional",
        pos="-.3 -.35 1.1",
        dir=".2 .3 -.6",
        intensity="10000",
        diffuse="1 .96 .9",
        castshadow="true",
    )
    for name, pos, direction, intensity, color, shadow in (
        ("studio_key", "-.3 -.35 1.1", ".2 .3 -.6", "1200", "1 .94 .86", "false"),
        ("studio_fill", ".3 .25 .9", "-.3 -.2 -.4", "600", ".78 .87 1", "false"),
        ("studio_rim", "-.2 .3 1.0", ".1 -.3 -.4", "900", "1 1 1", "false"),
    ):
        ET.SubElement(
            world,
            "light",
            name=name,
            type="spot",
            pos=pos,
            dir=direction,
            intensity=intensity,
            diffuse=color,
            castshadow=shadow,
            cutoff="65",
            range="3",
            bulbradius=".08",
            nearz=".01",
        )
    # Visual-only ground cannot affect a dropped cube's physics.
    ET.SubElement(asset, "material", name="studio_ground", rgba=".12 .15 .19 1", metallic="0", roughness=".8")
    ET.SubElement(
        world,
        "geom",
        name="studio_ground",
        type="plane",
        # MuJoCo/MotrixSim plane size x/y of zero denotes an unbounded plane.
        size="0 0 .01",
        pos="0 0 .30",
        contype="0",
        conaffinity="0",
        density="0",
        group="1",
        material="studio_ground",
    )


def _style_pen(root: ET.Element) -> None:
    asset = root.find("asset")
    palette = {
        "metal_silver": (".64 .66 .69 1", ".82", ".28", ".35"),
        "matte_black": (".025 .032 .045 1", "0", ".62", ".12"),
        "sensor_pad": (".012 .016 .022 1", "0", ".85", ".08"),
        "pen_white": (".85 .88 .92 1", "0", ".38", ".18"),
        "pen_bottom_material": (".035 .28 .42 1", ".25", ".32", ".2"),
        "pen_top_material": (".75 .20 .055 1", ".25", ".32", ".2"),
    }
    for material in asset.findall("material"):
        if material.get("name") not in palette:
            continue
        rgba, metallic, roughness, reflectance = palette[material.get("name")]
        material.attrib.update(rgba=rgba, metallic=metallic, roughness=roughness, reflectance=reflectance)
    # Local geom colors override material rgba; clear only visual hand meshes.
    for geom in root.findall(".//geom"):
        if geom.get("group") == "1" and geom.get("material") in palette:
            geom.attrib.pop("rgba", None)


def _add_pen_reference(root: ET.Element) -> None:
    ET.SubElement(
        root.find("asset"),
        "material",
        name="reference_pen_material",
        rgba=".05 .8 1 .28",
        alpha_mode="blend",
        metallic="0",
        roughness=".6",
        reflectance=".05",
    )
    world = root.find("worldbody")
    ghost = ET.SubElement(world, "body", name="reference_pen", mocap="true")
    for geom in world.find("body[@name='cube']").findall("geom"):
        marker = copy.deepcopy(geom)
        marker.set("name", "reference_" + geom.get("name"))
        marker.attrib.update(material="reference_pen_material", contype="0", conaffinity="0", density="0", group="1")
        ghost.append(marker)


def build_scene(source: Path, *, enhanced: bool) -> bytes:
    root = ET.parse(source).getroot()
    root.tag = "motrix"
    # Only the palm needs edits. Keep large mesh declarations and exclusion
    # lists linked to the upstream snapshot rather than copying them twice.
    for parent in root.iter():
        for include in parent.findall("include"):
            fragment = source.parent / include.attrib["file"]
            if enhanced and fragment.name == "hand_palm.xml":
                index = list(parent).index(include)
                parent[index : index + 1] = list(ET.parse(fragment).getroot())
            else:
                include.set("file", "../../hand2/mjcf/" + fragment.name)
    output_dir = ASSET_DIR / "hand2_visual/mjcf"
    compiler = root.find("compiler")
    mesh_dir = (source.parent / compiler.get("meshdir", "")).resolve()
    compiler.set("meshdir", os.path.relpath(mesh_dir, output_dir))
    if source.name == "reorient.xml":
        _add_cube_visual(root, enhanced=enhanced)
    elif source.name == "pen_spin.xml":
        if enhanced:
            _style_pen(root)
        _add_pen_reference(root)
    else:
        raise ValueError(f"Unsupported scene: {source}")
    if enhanced:
        apply_hand_visual(root)
        _add_studio(root)
    # The compiler resolves mesh files against meshdir, textures against the XML.
    for item in root.find("asset"):
        filename = item.get("file")
        if filename and Path(filename).is_absolute():
            base = mesh_dir if item.tag == "mesh" else output_dir
            item.set("file", os.path.relpath(filename, base))
    ET.indent(root)
    return (
        f"<!-- Generated from hand2/mjcf/{source.name}; do not edit. -->\n".encode()
        + ET.tostring(root, encoding="utf-8")
        + b"\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify packaged scenes without writing files")
    args = parser.parse_args()
    manifest = ASSET_DIR / "manifest.json"
    entries = json.loads(manifest.read_text())
    outputs = {}
    for name in ("pen_spin.xml", "reorient.xml"):
        for enhanced in (False, True):
            path = ASSET_DIR / "hand2_visual/mjcf" / (name if enhanced else f"original_{name}")
            outputs[path] = build_scene(ASSET_DIR / "hand2/mjcf" / name, enhanced=enhanced)
            entries[str(path.relative_to(ASSET_DIR))] = hashlib.sha256(outputs[path]).hexdigest()
    entries["MODEL_VARIANTS.md"] = hashlib.sha256((ASSET_DIR / "MODEL_VARIANTS.md").read_bytes()).hexdigest()
    outputs[manifest] = (json.dumps(entries, indent=2, sort_keys=True) + "\n").encode()
    for path, content in outputs.items():
        if path.is_file() and path.read_bytes() == content:
            continue
        if args.check:
            raise SystemExit(f"Outdated visual asset: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        print(path.relative_to(ASSET_DIR))


if __name__ == "__main__":
    main()
