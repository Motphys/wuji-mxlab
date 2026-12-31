"""Evaluate a Wuji checkpoint using its saved task and print a short summary."""

import math

import yaml
from evaluation.evaluate_reorient import argument_parser, save_result

from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import PEN_TASK, SINGLE_AXIS_TASK
from wuji_mxlab.utils.play_runner import find_task_config


def main() -> None:
    parser = argument_parser(__doc__, auto_task=True)
    args = parser.parse_args()
    checkpoint = args.checkpoint
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
    try:
        config = args.task_config or find_task_config(checkpoint)
        task = yaml.safe_load(config.read_text())["task"]
        env, algo = task["env"], task["algo"]
    except (OSError, ValueError, yaml.YAMLError, KeyError, TypeError) as exc:
        parser.error(f"Cannot read task.env and task.algo from training config: {exc}")
    if algo == "supermimic" and env in (PEN_TASK + "-supermimic", "wuji-hand2-reorient-supermimic"):
        env = env.removesuffix("-supermimic")
    elif algo != "appo" or env not in ("wuji-hand2-reorient", PEN_TASK, SINGLE_AXIS_TASK):
        parser.error(f"Unsupported Wuji task: {env}/{algo}")
    if args.steps < 1 or args.num_envs < 1:
        parser.error("--steps and --num-envs must be positive")
    output = args.output or checkpoint.with_suffix(".eval.json")
    if output.resolve() in (checkpoint.resolve(), config.resolve()):
        parser.error("Output must not overwrite the checkpoint or its task config")

    print(f"{env} | {args.num_envs} envs × {args.steps} steps | seed {args.seed}")
    if env == "wuji-hand2-reorient":
        from evaluation.evaluate_reorient import evaluate

        result = evaluate(checkpoint, args.num_envs, args.steps, args.seed, task_config=config)
        print(f"Goals/env: {result['goals_per_env']:.2f} | Terminations: {result['terminations_total']}")
    else:
        from evaluation.evaluate_pen_spin import evaluate

        result = evaluate(
            checkpoint, args.num_envs, args.steps, args.seed, task_config=config, single_axis=env == SINGLE_AXIS_TASK
        )
        rate = result["whole_clip_completion_rate"]
        completion = f"{rate:.1%}" if rate is not None else "N/A (no finished episodes)"
        print(
            f"Clip completion: {completion} | Position error: {result['mean_position_error_m'] * 1000:.2f} mm"
            f" | Axis error: {math.degrees(result['mean_shaft_error_rad']):.2f}°"
        )
    save_result(result, output, print_json=False)
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
