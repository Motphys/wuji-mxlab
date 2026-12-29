# SPDX-License-Identifier: Apache-2.0
"""Playback scene selection and camera setup for Hand 2."""

from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path

from motrix_env_core.config.scene import SceneCfg, SystemCameraCfg
from motrix_env_core.manager.env import ManagerBasedEnvCfg, ManagerEnv
from motrix_env_core.renderer import RecordConfig, RenderConfig, VideoRecorder

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import ASSET_DIR

ORIGINAL = ASSET_DIR / "hand2/mjcf"
STUDIO = ASSET_DIR / "hand2_visual/mjcf"


def playback_scene(scene: SceneCfg, *, enhanced: bool, num_envs: int = 1, spacing: float = 0.35) -> SceneCfg:
    """Override the packaged scene and camera, retaining task sensors and other bindings."""
    source = Path(scene.file)
    if source not in (ORIGINAL / "pen_spin.xml", ORIGINAL / "reorient.xml"):
        raise ValueError(f"No playback asset for {source}")
    pen = source.name == "pen_spin.xml"
    cols = math.ceil(math.sqrt(num_envs))
    rows = math.ceil(num_envs / cols)
    width, depth = (cols - 1) * spacing, (rows - 1) * spacing
    camera = SystemCameraCfg(
        lookat=((-0.028 if pen else -0.06) + width / 2, depth / 2, 0.50 if pen else 0.58),
        distance=(0.5 if pen else 0.52) + width * 4 / 3,
        elevation=-70.0 if pen else -38.0,
        azimuth=90.0,
    )
    filename = source.name if enhanced else f"original_{source.name}"
    return replace(scene, file=str(STUDIO / filename), system_camera=camera)


def configure_playback(cfg: ManagerBasedEnvCfg, *, recording: bool = False) -> None:
    """Select visuals on a fresh play config, never on the training/evaluation config."""
    mode = os.environ.get("WUJI_VISUAL", "enhanced" if recording else "original")
    if mode not in ("original", "enhanced"):
        raise ValueError("WUJI_VISUAL must be original or enhanced")
    if cfg.scene.file is not None and Path(cfg.scene.file).parent == ORIGINAL:
        cfg.render_spacing = 0.35
        cfg.scene = playback_scene(cfg.scene, enhanced=mode == "enhanced", spacing=cfg.render_spacing)


def create_recorder(env: ManagerEnv, recording: RecordConfig) -> VideoRecorder:
    """Prime the offscreen camera before starting the video clock, without stepping physics."""
    frames = env.create_renderer(RenderConfig(headless=True, record=recording))
    try:
        frames.capture()
        return VideoRecorder(
            frames,
            control_dt=env.cfg.ctrl_dt,
            path=recording.path,
            fps=recording.fps,
            num_frames=recording.num_frames,
        )
    except Exception:
        frames.close()
        raise
