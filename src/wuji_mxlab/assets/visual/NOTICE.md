# Replay-only visual textures

Six source ArUco PNGs copied from wuji-mjlab assets/objects/inhand_object/textures.
Copyright 2026 Wuji Technology Co., Ltd.; Apache-2.0, see ../LICENSE-wuji-mjlab.

Physical face mapping is +X RIGHT_purple, -X LEFT_blue, +Y TOP_red,
-Y BOTTOM_cyan, +Z FRONT_green, -Z BACK_black. Names are historical and must
not be interpreted as a different axis convention. The studio scene uses
explicit 2D UV face meshes for the six textures. Physical collision geoms, inertials and all joint/actuator parameters
remain unchanged; added faces and reference marker have zero density/collision.
SSGI is screen-space approximate GI, not path tracing or baked global lighting.

## Hand visual skin

The enhanced hand uses Wuji Hand 2 (Beta 1) right-hand OBJ meshes and albedo,
normal and ORM textures distributed with the MotrixSim examples.
Copyright (c) 2025 Wuji Technology. See the original
[license](../hand2_visual/LICENSE-wuji-hand) and [notice](../hand2_visual/NOTICE-wuji-hand).

The offline scene builder aligns the meshes to the calibrated hand links and
retains the original mount. The meshes add no mass or collisions. Their surfaces
may not coincide exactly with the collision geometry. No external checkout is
needed for playback.
