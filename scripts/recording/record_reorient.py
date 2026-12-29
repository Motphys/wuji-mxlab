"""Record finite deterministic cube playback through the backend-neutral renderer."""

import argparse
from pathlib import Path

import torch
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.renderer import RecordConfig

from wuji_mxlab.tasks.reorient.reorient_env_cfg import make_reorient_cfg
from wuji_mxlab.utils.play_runner import load_policy
from wuji_mxlab.visualization import configure_playback, create_recorder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("seconds must be positive")
    torch.manual_seed(args.seed)
    recording = RecordConfig(width=640, height=480, path=args.output, fps=25, num_frames=round(args.seconds * 25))
    cfg = make_reorient_cfg().for_evaluation()
    configure_playback(cfg, recording=True)
    env = ManagerEnv(cfg, num_envs=1, seed=args.seed, headless=True, record=recording)
    state = env.reset()
    policy = load_policy(
        args.checkpoint, None, state.obs.policy.shape[-1], 20, "checkpoint", "wuji-hand2-reorient", num_envs=1
    )
    renderer = create_recorder(env, recording)
    try:
        with torch.inference_mode():
            while True:
                state = env.step(policy(state.obs.policy, state.done))
                if renderer.render() is False:
                    break
    finally:
        renderer.close()
    print(args.output)


if __name__ == "__main__":
    main()
