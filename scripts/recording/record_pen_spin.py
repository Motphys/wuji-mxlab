"""Record deterministic pen playback with a single system camera."""

import argparse
import json
import math
from pathlib import Path

import torch
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.renderer import RecordConfig

from wuji_mxlab.tasks.pen_spin.motion import load_motion
from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import pen_evaluation_cfg
from wuji_mxlab.utils.play_runner import load_actor, pen_action
from wuji_mxlab.visualization import configure_playback, create_recorder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--clip-index", type=int, help="Record one complete catalog clip, no random selection")
    parser.add_argument(
        "--single-axis",
        action="store_true",
        help="Record single-axis recipe instead of the default continuous multi-axis recipe",
    )
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("seconds must be positive")
    torch.manual_seed(args.seed)
    task, cfg = pen_evaluation_cfg(single_axis=args.single_axis)
    cfg.commands["motion"].first_frame_hold_prob = 0.0
    clip_id = None
    if args.clip_index is not None:
        catalog = load_motion(cfg.commands["motion"].recipe_path)
        if not 0 <= args.clip_index < len(catalog.clip_ids):
            parser.error("clip-index is outside the reference catalog")
        clip_id = catalog.clip_ids[args.clip_index]
        recipe = Path(".cache/visualization") / f"{task}-record-clip-{args.clip_index}.json"
        recipe.parent.mkdir(parents=True, exist_ok=True)
        recipe.write_text(json.dumps({"schema": "wuji_pen_spin_recipe:1", "clips": [clip_id]}))
        cfg.commands["motion"].recipe_path = str(recipe.resolve())
        args.seconds = int(catalog.trajectory_lengths[args.clip_index]) * cfg.ctrl_dt
    recording = RecordConfig(width=1280, height=960, path=args.output, fps=25, num_frames=math.ceil(args.seconds * 25))
    configure_playback(cfg, recording=True)
    env = ManagerEnv(cfg, num_envs=1, seed=args.seed, headless=True, record=recording)
    state = env.reset()
    actor = load_actor(args.checkpoint, None, state.obs.policy.shape[-1], 20, "checkpoint", task)
    renderer = create_recorder(env, recording)
    failures = 0
    completed = 0
    try:
        with torch.inference_mode():
            while True:
                state = env.step(pen_action(actor, env, state.obs.policy))
                failures += int(state.terminated.sum())
                completed += int((state.metrics["reference_end"].bool() & ~state.terminated).sum())
                if renderer.render() is False:
                    break
    finally:
        renderer.close()
    metadata = {
        "task": task,
        "sim_dt": cfg.sim.dt,
        "control_dt": cfg.ctrl_dt,
        "clip_id": clip_id,
        "clip_index": args.clip_index,
        "seconds": args.seconds,
        "num_envs": env.num_envs,
        "seed": args.seed,
        "failed_episodes": failures,
        "completed_episodes": completed,
        "checkpoint": str(args.checkpoint),
        "note": "Auto-reset remains enabled; any failure means playback is not uninterrupted full-clip tracking.",
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
