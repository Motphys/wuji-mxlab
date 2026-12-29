# Hand 2 asset layout

The original hand and the visual modification are sibling directories:

```text
hand2/
  mjcf/hand_palm.xml          # pen and standalone palm, fingers, covers and jig
  mjcf/hand_meshes.xml        # shared mesh declarations including the palm hull
  mjcf/hand_exclusions.xml    # shared body collision exclusions
  mjcf/right_with_glove.xml   # hand-only entry, pen calibration
  mjcf/reorient.xml           # mount-rooted cube task and wrist tag
  mjcf/pen_spin.xml           # calibrated task scene, MotrixSim-compatible actuators
  meshes/right/              # original vendor mesh filenames and directory layout
hand2_visual/
  mjcf/original_pen_spin.xml  # original hand and pen reference
  mjcf/original_reorient.xml  # original hand and matching six-face cubes
  mjcf/pen_spin.xml           # derived pen studio with a reference marker
  mjcf/reorient.xml           # derived cube studio with a reference marker
  visual.xml                 # visual overlay definition
  meshes/                    # detailed right-hand meshes
  textures/                  # albedo, normal, ORM
```

## Regenerate the nominal scenes

Run from the repository root using **the upstream Python environment**, not the
training environment. The checked-in snapshot uses wuji-mjlab `4fafea5`,
`wuji-hand2-2-description==2026.12.21`, `mjlab==1.6.0` and `mujoco==3.11.0`.
Keep the description version pinned: older releases give different inertias.

```bash
export MJLAB_ROOT=/path/to/wuji-mjlab
export MJLAB_PYTHON="$MJLAB_ROOT/.pixi/envs/default/bin/python"
PYTHONPATH="$MJLAB_ROOT/src" "$MJLAB_PYTHON" scripts/assets/export_mjlab_assets.py --check
# To refresh the snapshot, omit --check and review the generated diff.
# Then in the regular MXLab environment:
source .venv/bin/activate
python scripts/assets/build_visual_scenes.py
python scripts/assets/build_visual_scenes.py --check
python -m pytest -q tests/test_contacts.py tests/test_visualization.py tests/test_motion.py
```

The exporter builds the upstream training Scene before randomization, stages
both tasks, compiles the result and compares nominal parameters by name before
writing. `--check` verifies the original exports independently of the studio builder.
The existing metadata supplies the task interface (joint order, reference poses,
evaluation conventions); mismatched calibration frames require manual review.
No MJLab checkout or MuJoCo installation is needed at training or inference time.

The two tasks share meshes and the 15 upstream body exclusions. Reorient keeps
its own palm subtree because its contact geometry differs from PenSpin. The
exporter folds the zero-offset mocap wrapper into the hand root, keeps the
free object after the hand in DOF order, and converts affine position servos
to position shorthand for gain randomization. MXLab registers its own sensors,
uses its own solver budget and restores task state on reset. Do not use the
pen's uninitialized XML pose as a clip. Training uses the configured 10 ms
physics step. The Actor uses the task configuration's declared observation history; no low-pass velocity sensor is included in the static asset.

## Select a scene

Training and `for_evaluation()` use `hand2/mjcf/` without reference markers.
`for_play()` starts from the evaluation settings and selects a playback scene
before the standard `ManagerEnv` is constructed. `mxlab play` defaults to
`original` (including `record_video=true`); the standalone recording scripts
default to `enhanced` and prime the camera before encoding. Both accept
`WUJI_VISUAL=original` or `WUJI_VISUAL=enhanced`. For example:

```bash
WUJI_VISUAL=enhanced mxlab play env=wuji-hand2-reorient num_envs=1
```

For an explicit Python override, keep the original scene's sensor and asset
bindings and replace only its file and system camera before environment creation:

```python
from motrix_env_core import registry
from wuji_mxlab.visualization import playback_scene

name = "wuji-hand2-pen-spin"
cfg = registry.make_env_config(name)
scene = playback_scene(cfg.scene, enhanced=False)
env = registry.make(name, mode="play", num_envs=1, env_cfg_override={"scene": scene})
```

Both variants display a reference marker. `enhanced=True` additionally selects the studio and hand skin. For a grid, pass the same `num_envs` and `spacing=cfg.render_spacing` to
`playback_scene` as used for rendering. The recording scripts use one environment:
MotrixSim 1.1.0 system-camera capture failed with the 16-instance grid on the
validation machine. Use `num_envs=1` for CLI playback and offscreen capture.

## Update enhanced assets

After changing the upstream snapshot or the visual skin, rebuild the four generated
files with `python scripts/assets/build_visual_scenes.py`. Do not edit the derived
XML by hand. The builder keeps mesh and contact exclusion includes relative to
the source tree, adds non-colliding reference markers to both variants and applies the
hand skin and studio only to the enhanced variant. It requires neither MJLab nor MuJoCo.
`--check` verifies the packaged derivatives without writing. Runtime scene
selection never generates MJCF. Both tasks use standard `step` and
`sim_reset` events to display the evaluated reference or the new start pose.
The cube marker stays fixed above the palm. When the command advances, the new
orientation appears on the next control step; reset rows show their new goal
immediately. Neither marker requires an observation or physics callback. See [visual resources and licenses](visual/NOTICE.md).
