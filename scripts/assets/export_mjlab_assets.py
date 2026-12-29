#!/usr/bin/env python3
"""Generate packaged Hand 2 scenes in the upstream MJLab environment, not at runtime."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import tempfile
import tomllib
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path

import mujoco as mj
import numpy as np
import wuji_mjlab
from mjlab.scene import Scene
from wuji_mjlab.tasks.pen_spin.config.wuji_hand2.env_cfgs import wuji_hand2_pen_spin_env_cfg
from wuji_mjlab.tasks.reorient.config.wuji_hand2.env_cfgs import wuji_hand2_reorient_env_cfg

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path("src/wuji_mxlab/assets")
MJCF = Path("hand2/mjcf")


def xml(node: ET.Element) -> bytes:
    ET.indent(node)
    node.tail = None
    return ET.tostring(node, encoding="utf-8") + b"\n"


def strip(name: str) -> str:
    return name.removeprefix("robot/").removeprefix("object/")


def put(files: dict, name: Path, content: bytes):
    if files.setdefault(name, content) != content:
        raise ValueError(f"Conflicting shared asset: {name}")


def adapt(root, folder, files, pen, model):
    # Keep MXLab's pre-migration solver budget, not MjSpec serialization defaults.
    if root.find("option") is not None:
        raise ValueError("Review newly exported simulation options before updating the MXLab budget")
    root.insert(1, ET.Element("option", timestep="0.005" if pen else "0.01", iterations="10", tolerance="1e-8"))
    # Drop source instrumentation and renderer settings, never physics geoms.
    for tag in ("sensor", "visual", "statistic", "size"):
        for node in root.findall(tag):
            root.remove(node)
    for node in root.iter():
        for key, val in node.attrib.items():
            if key not in ("class", "childclass") and not key.startswith("file"):
                node.set(key, strip(val))
    asset = root.find("asset")
    meshes = ET.Element("mujoco")
    used = {g.get("mesh") for g in root.iter("geom")}
    for mesh in asset.findall("mesh"):
        asset.remove(mesh)
        if mesh.get("name") not in used:
            continue
        mesh.attrib.pop("content_type", None)
        if "file" in mesh.attrib:
            src = (folder / "assets" / mesh.get("file")).resolve()
            if not src.is_relative_to(folder.resolve()):
                raise ValueError(src)
            put(files, Path("hand2/meshes/right") / src.name, src.read_bytes())
            mesh.set("file", src.name)
        meshes.append(mesh)
    meshes[:] = sorted(meshes, key=lambda m: m.attrib["name"])
    put(files, MJCF / "hand_meshes.xml", xml(meshes))
    root.find("compiler").set("meshdir", "../meshes/right")
    asset.insert(0, ET.Element("include", file="hand_meshes.xml"))
    # Studio builders supply the six face textures and the pen palette.
    for texture in asset.findall("texture"):
        asset.remove(texture)
    for material in asset.findall("material"):
        material.attrib.pop("texture", None)
        material.attrib.pop("specular", None)
        if pen and material.get("name") in ("white", "top_material", "bottom_material"):
            name = material.get("name")
            material.set("name", "pen_" + name)
            for geom in root.findall(f".//geom[@material='{name}']"):
                geom.set("material", "pen_" + name)
    for actuator in root.find("actuator"):
        gain = actuator.attrib.pop("gainprm")
        bias = actuator.attrib.pop("biasprm").split()
        if (
            actuator.tag != "general"
            or actuator.attrib.pop("biastype") != "affine"
            or len(bias) != 3
            or float(bias[0]) != 0
            or float(bias[1]) != -float(gain)
            or float(bias[2]) > 0
        ):
            raise ValueError(f"Not a position servo: {actuator.attrib}")
        actuator.tag = "position"
        actuator.set("kp", gain)
        actuator.set("kv", str(-float(bias[2])))
    world = root.find("worldbody")
    base = world.find("body[@name='mocap_base']")
    hand = base.find("body")
    expected = "right_palm_link" if pen else "right_mount"
    if len(base) != 1 or hand.attrib != {"name": expected} or base.get("mocap") != "true":
        raise ValueError("Unexpected mounting transform")
    # MXLab writes mount rotation directly. Keep hand DOFs before the free object.
    mount = model.body("robot/mocap_base")
    hand.set("mocap", "true")
    for attr in ("pos", "quat"):
        hand.set(attr, " ".join(map(str, getattr(mount, attr))))
    # Preserve rotor inertia beyond the six significant digits of MjSpec.to_xml.
    for joint in hand.iter("joint"):
        index = model.joint("robot/" + joint.attrib["name"]).dofadr[0]
        joint.set("armature", str(model.dof_armature[index]))
    world.remove(base)
    obj = world.find("body[@name='cube']")
    world.insert(list(world).index(obj), hand)
    if pen and any("qpos" in k.attrib or "qvel" in k.attrib for k in root.iter("key")):
        raise ValueError("New pen keyframe needs DOF remapping")
    contact = root.find("contact")
    fragment = ET.Element("mujoco")
    fragment.extend(contact)
    put(files, MJCF / "hand_exclusions.xml", xml(fragment))
    contact[:] = [ET.Element("include", file="hand_exclusions.xml")]
    if pen:
        palm = ET.Element("mujoco")
        palm.extend(hand)
        put(files, MJCF / "hand_palm.xml", xml(palm))
        hand[:] = [ET.Element("include", file="hand_palm.xml")]
        glove = copy.deepcopy(root)
        glove.find("worldbody")[:] = [ET.Element("body", name=expected)]
        ET.SubElement(glove.find("worldbody/body"), "include", file="hand_palm.xml")
        glove.remove(glove.find("keyframe"))
        put(files, MJCF / "right_with_glove.xml", xml(glove))
    return xml(root)


def validate(source, packaged):
    """Compare actual compiled parameters, allowing for XML export precision."""

    def check(x, y):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-9)

    if (source.nu, source.ngeom, source.njnt, source.nexclude) != (
        packaged.nu,
        packaged.ngeom,
        packaged.njnt,
        packaged.nexclude,
    ):
        raise ValueError("Scene element count changed")

    def exclusions(model):
        return {
            tuple(sorted(strip(model.body(index).name) for index in (int(sig) >> 16, int(sig) & 65535)))
            for sig in model.exclude_signature
        }

    if exclusions(source) != exclusions(packaged):
        raise ValueError("Body collision exclusions changed")
    for i in range(source.nu):
        j = packaged.actuator(strip(source.actuator(i).name)).id
        for field in ("gainprm", "biasprm", "forcerange", "ctrlrange"):
            check(getattr(source, "actuator_" + field)[i], getattr(packaged, "actuator_" + field)[j])
    for i in range(source.njnt):
        j = packaged.joint(strip(source.joint(i).name)).id
        for field in ("axis", "range", "actfrcrange", "type"):
            check(getattr(source, "jnt_" + field)[i], getattr(packaged, "jnt_" + field)[j])
        for field in ("armature", "damping", "frictionloss"):
            check(
                getattr(source, "dof_" + field)[source.jnt_dofadr[i]],
                getattr(packaged, "dof_" + field)[packaged.jnt_dofadr[j]],
            )
    for i in range(1, source.nbody):
        name = strip(source.body(i).name)
        if name == "mocap_base":
            continue
        x, y = source.body(i), packaged.body(name)
        for field in ("mass", "ipos", "inertia"):
            check(getattr(x, field), getattr(y, field))
        check(abs(x.iquat @ y.iquat), 1.0)
    for i in range(source.ngeom):
        x = source.geom(i)
        if not x.name:
            continue
        y = packaged.geom(strip(x.name))
        for field in ("type", "contype", "conaffinity", "condim", "priority", "solref", "solimp", "friction", "size"):
            check(getattr(x, field), getattr(y, field))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with committed assets without writing them")
    args = parser.parse_args()
    assets = ROOT / ASSETS
    files = {}
    models = {}
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for task, make in [("pen_spin", wuji_hand2_pen_spin_env_cfg), ("reorient", wuji_hand2_reorient_env_cfg)]:
            cfg = make()
            cfg.scene.num_envs = 1
            scene = Scene(cfg.scene, device="cpu")
            models[task] = scene.compile()
            folder = stage / task
            scene.write(folder)
            files[MJCF / (task + ".xml")] = adapt(
                ET.parse(folder / "scene.xml").getroot(), folder, files, task == "pen_spin", models[task]
            )
        metadata = json.loads((assets / "metadata.json").read_text())
        metadata["source"] = (
            "wuji-mjlab "
            + tomllib.loads((Path(wuji_mjlab.__file__).parents[2] / "pyproject.toml").read_text())["project"]["version"]
            + "; wuji-hand2-2-description "
            + version("wuji-hand2-2-description")
        )
        metadata["initialization"] = (
            "Apply default_joint_pos and matching ctrl on reset. The init_state key is not automatic."
        )
        pen = models["pen_spin"]
        cube = models["reorient"]
        # These fields also define the fixed evaluation manifests and motion frame.
        # Never silently move them when upgrading the upstream package.
        np.testing.assert_allclose(cube.key_qpos[0, :20], metadata["default_joint_pos"])
        np.testing.assert_allclose(cube.key_qpos[0, 20:23], metadata["cube_initial_pos"])
        for m, pose in [
            (pen, metadata["pen_spin"]["fixed_wrist_pose_wxyz"]),
            (cube, metadata["root_pos"] + metadata["root_quat"]),
        ]:
            base = m.body("robot/mocap_base")
            np.testing.assert_allclose(np.r_[base.pos, base.quat], pose, atol=1e-8)
            if [strip(m.actuator(i).name) for i in range(m.nu)] != metadata["actuator_names"]:
                raise ValueError("Actuator order changed")
        for i, n in enumerate(metadata["joint_names"]):
            for m in (pen, cube):
                j = m.joint("robot/" + n).id
                np.testing.assert_allclose(m.jnt_range[j], metadata["joint_limits"][i], atol=1e-6)
                np.testing.assert_allclose(m.jnt_actfrcrange[j], m.actuator_forcerange[i])
            np.testing.assert_allclose(pen.actuator_forcerange[i], cube.actuator_forcerange[i])
            cap = float(pen.actuator_forcerange[i, 1])
            arm = float(pen.dof_armature[pen.joint("robot/" + n).dofadr[0]])
            metadata["reorient_constants"]["HAND2_REORIENT_ACTUATOR_FORCE_LIMITS"][n] = cap
            metadata["reorient_constants"]["HAND2_REORIENT_ACTUATOR_GAINS"][n] = [
                float(cube.actuator_gainprm[i, 0]),
                float(-cube.actuator_biasprm[i, 2]),
            ]
            metadata["pen_spin_constants"]["PEN_SPIN_HAND2_TORQUE_LIMIT"][i] = cap
            metadata["pen_spin_constants"]["PEN_SPIN_HAND2_ARMATURE"][i] = arm
            metadata["pen_spin"]["calibration"][i].update(
                joint=n,
                kp=float(pen.actuator_gainprm[i, 0]),
                kv=float(-pen.actuator_biasprm[i, 2]),
                joint_torque_limit=cap,
                actuator_torque_limit=cap,
            )
        files[Path("metadata.json")] = (json.dumps(metadata, indent=2, ensure_ascii=False) + "\n").encode()
        out = stage / ASSETS
        for name, data in files.items():
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            (out / name).write_bytes(data)
        for task, model in models.items():
            validate(model, mj.MjModel.from_xml_path(str(out / MJCF / (task + ".xml"))))
        mj.MjModel.from_xml_path(str(out / MJCF / "right_with_glove.xml"))
        manifest = json.loads((assets / "manifest.json").read_text())
        for doc in ("MODEL_VARIANTS.md", "NOTICE.md"):
            if doc in manifest:
                manifest[doc] = hashlib.sha256((assets / doc).read_bytes()).hexdigest()
        for name, data in files.items():
            manifest[str(name)] = hashlib.sha256(data).hexdigest()
        files[Path("manifest.json")] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        changed = [
            name
            for name, data in files.items()
            if not (assets / name).is_file() or (assets / name).read_bytes() != data
        ]
        if args.check and changed:
            raise SystemExit(f"Outdated assets: {changed}")
        for name in changed:
            (assets / name).write_bytes(files[name])
        print(metadata["source"], len(files), "verified outputs;", len(changed), "updated")


if __name__ == "__main__":
    main()
