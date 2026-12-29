"""Summarize recorded training windows without confusing failure flags with errors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def summarize(run_dir: Path, window: int) -> dict[str, object]:
    events = EventAccumulator(str(run_dir), size_guidance={"scalars": 0}).Reload()
    metrics: dict[str, object] = {}
    for tag in events.Tags()["scalars"]:
        if not tag.startswith(("episode/", "train/", "env/", "reward/", "collector/")):
            continue
        values = events.Scalars(tag)
        recent = values[-window:]
        previous = values[-2 * window : -window]
        current_mean = sum(item.value for item in recent) / len(recent)
        previous_mean = sum(item.value for item in previous) / len(previous) if previous else None
        metrics[tag] = {
            "last_iteration": recent[-1].step,
            "last": recent[-1].value,
            "window_samples": len(recent),
            "window_mean": current_mean,
            "previous_window_mean": previous_mean,
            "change": current_mean - previous_mean if previous_mean is not None else None,
        }
    return {
        "run_dir": str(run_dir.resolve()),
        "window_logged_samples": window,
        "note": "env/position and env/shaft are failure masks, not tracking errors; "
        "episode return/length use adaptive starts and do not measure whole-clip completion",
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--window", type=int, default=10, help="Number of logged samples, not iterations")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    result = json.dumps(summarize(args.run_dir, args.window), indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
