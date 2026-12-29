# Hand and task assets

## Hand 2 original resources

`scripts/assets/export_mjlab_assets.py` builds both task scenes from wuji-mjlab
`4fafea5` and wuji-hand2-2-description `2026.12.21`. The exported scenes
retain upstream hardware masks, body exclusions, joint dynamics and task
calibrations, including PenSpin's mount and five jig collision boxes. Hardware
meshes are packaged under `hand2/meshes/right/`. The hand-only model is a
pen-calibrated derivative, not the original vendor XML.

Hand models and meshes derive from Wuji Technology's MIT-licensed description
assets. See LICENSE-wuji-description and LICENSE-wuji-hand2-2-description.
Task calibration and pen/cube assets derive from wuji-mjlab, Copyright2026
Wuji Technology Co., Ltd., under Apache-2.0; see LICENSE-wuji-mjlab.

## Playback visuals

`hand2_visual/` contains playback scenes for Wuji Hand 2. Both variants show
reference targets. The enhanced variant also uses detailed hand meshes and
textures. These visual additions do not change the training model's collision
geometry, inertias, joints or actuator calibration.

See [visual asset credits](visual/NOTICE.md) and the original
[license](hand2_visual/LICENSE-wuji-hand) and [notice](hand2_visual/NOTICE-wuji-hand).

## Runtime differences

The adapted scenes do not implement MuJoCo-specific integrator/Jacobian options.
MotrixSim uses its own contact solver; identical nominal geometry and parameters
are not a guarantee of equivalent dynamics. Original mesh collisions are convex.
The task owns domain randomization, control frequency and reference reset state.
The canonical reference data is separately distributed in data/pen_spin.

`manifest.json` records the SHA-256 of current asset files. See MODEL_VARIANTS.md
for model selection and resource layout. Historical experimental model variants
and their obsolete generators are not part of the distributed asset tree.
