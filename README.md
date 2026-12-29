# Wuji MXLab

**[Training Results](https://motphys.github.io/wuji-mxlab/)** · [Multi-axis Pen Spin](https://motphys.github.io/wuji-mxlab/#pen) · [Cube Reorientation](https://motphys.github.io/wuji-mxlab/#cube) · [Quick Start](#quick-start)

Wuji MXLab implements Wuji Hand 2 dexterous manipulation tasks on [MotrixLab](https://github.com/Motphys/MotrixLab) and MotrixSim. Policies use APPO at 50 Hz. This repository contains simulation training and evaluation only; it does not include Hand 1 or hardware deployment.

## Migration Results: MotrixLab vs. MJLab

In the three-way comparison, MotrixLab completed **200/200 cube trials and 18/18 multi-axis pen trajectories**. Compared with MJLab at the same sample budget, training time was reduced by **71.6%** for cube reorientation and **67.4%** for pen spinning. Click the chart to view policy videos, interactive training curves, and per-case results.

[![Training performance comparison](web/showcase/training-comparison.png)](https://motphys.github.io/wuji-mxlab/)

All runs were trained serially on the same AMD EPYC 9J14 host with 96 cores / 192 threads and one NVIDIA RTX 4090 with 48 GiB.

| Cube Reorientation | Multi-axis Pen Spin |
| --- | --- |
| ![Cube reorientation preview](web/showcase/cube.gif) | ![Multi-axis pen spin preview](web/showcase/pen.gif) |


| Evaluation metric | MotrixLab | MJLab · Same samples | MJLab · Same iterations |
| --- | ---: | ---: | ---: |
| Cube · completed trials | 200/200 | 198/200 | 200/200 |
| Cube · mean successful completion time | 1.523 s | 2.622 s | 1.723 s |
| Multi-axis pen · nominal / combined completed | 9/9 · 9/9 | 8/9 · 8/9 | 9/9 · 9/9 |
| Multi-axis pen · nominal mean position error | 5.11 mm | 8.93 mm | 6.65 mm |
| Multi-axis pen · combined mean position error | 5.53 mm | 9.33 mm | 7.05 mm |
| Multi-axis pen · combined maximum shaft error | 30.60° | 64.08° | 38.99° |

All three runs were trained serially on the same EPYC 9J14 / RTX 4090 server. Cube used 3,000 iterations; pen used 2,000. The first two runs used 4,096 environments; the same-iteration MJLab run retained its original parallel scale. Pen errors are weighted by executed tracking steps and stop at the first failure.

**Timing measures the complete training recipe, not simulator speed alone.** Each run is a single seed, and algorithms, physics rates, and task settings differ. Cube training and the displayed policy use EMA 0.40. Single-axis and multi-axis pen tasks use K=5 and raw control-step joint velocity. The displayed pen policy uses three frames of pen-pose history. See the [experiment notes and setup details](https://motphys.github.io/wuji-mxlab/#performance) and the [per-case data and training curves](https://motphys.github.io/wuji-mxlab/#training).

[Migration from Wuji-MJLab](#migration) · [Quick Start](#quick-start) · [Policy Playback](#playback) · [Evaluation](#evaluation) · [Video Recording](#recording) · [Implementation](#implementation)

<a id="migration"></a>

## Migration from Wuji-MJLab

**Pen spinning defaults to the 03 continuous multi-axis recipe, matching Wuji-MJLab v2026.12.25.** The actor keeps the latest three pen-pose frames to handle finger handoffs. Use the `-single-axis` suffix for the single-axis recipe.

| Wuji-MJLab | MXLab |
| --- | --- |
| `WujiHand2_Reorient` | `task=wuji-hand2-reorient/motrix.appo` |
| `WujiHand2_PenSpin` · 03 multi-axis | `task=wuji-hand2-pen-spin/motrix.appo` |
| PenSpin · 01 single-axis | `task=wuji-hand2-pen-spin-single-axis/motrix.appo` |

The original project uses RSL-RL PPO; this project uses Motrix APPO. The task mapping does not imply identical hyperparameters, and original checkpoints are not directly compatible with MXLab.

## Quick Start

### Install

Use Python 3.11–3.13 and `uv`. The project uses PyTorch `2.12.0+cu130` and requires an NVIDIA driver compatible with CUDA 13.0. MotrixLab 0.6.0 and its components are installed from the official PyPI index.

```bash
uv sync --python 3.11
source .venv/bin/activate
mxlab --version
```

Run later commands from the repository root. In a new shell, activate the environment once with `source .venv/bin/activate`.

### Train

```bash
# Cube reorientation: 4,096 environments, 3,000 iterations, seed 42
mxlab train task=wuji-hand2-reorient/motrix.appo

# Default multi-axis pen spin: 4,096 environments, 2,000 iterations
mxlab train task=wuji-hand2-pen-spin/motrix.appo

# Single-axis pen spin: same APPO configuration, 01 reference recipe
mxlab train task=wuji-hand2-pen-spin-single-axis/motrix.appo
```

Training outputs are written to `runs/`, including TensorBoard logs, task configuration, metadata, and checkpoints.

<a id="playback"></a>

### Policy Playback

```bash
mxlab play env=wuji-hand2-reorient
mxlab play env=wuji-hand2-pen-spin
mxlab play env=wuji-hand2-pen-spin-single-axis
```

To play a specific checkpoint, keep its `metadata.json` and `task_config.yaml` alongside the checkpoint:

```bash
mxlab play env=wuji-hand2-pen-spin \
  policy=/path/to/run/checkpoints/checkpoint_2000.pt \
  num_envs=1
```

Both original and enhanced playback scenes show the live reference target. Set `WUJI_VISUAL=enhanced` to use the detailed hand skin and studio lighting; the default playback appearance is the original hand scene.

```bash
WUJI_VISUAL=enhanced mxlab play env=wuji-hand2-reorient num_envs=1
WUJI_VISUAL=enhanced mxlab play env=wuji-hand2-pen-spin num_envs=1
```

The reference cube stays fixed above the palm and shows the current target orientation. The translucent reference pen shows the current motion target. Training and headless evaluation use the original scene and do not load enhanced visual assets.

<a id="evaluation"></a>

### Evaluation

The unified daily evaluator detects the task from the checkpoint's `task_config.yaml`:

```bash
python scripts/eval.py /path/to/checkpoint.pt
```

It prints a short summary and writes `checkpoint.eval.json` beside the checkpoint. Use `python scripts/eval.py --help` for optional controls.

Continuous evaluation is not the same protocol as the fixed cases shown in the comparison table. For fixed scoring, use:

```bash
# Cube: common and holdout fixed cases
python scripts/evaluation/evaluate_reorient_trials.py checkpoint.pt \
  --cases evaluation/hand2-cube-common-v1.json \
  --output .cache/evaluation/cube-common.json

# Pen: generate and run the fixed 18-case manifest
python scripts/evaluation/evaluate_pen_spin.py \
  --create-perturbation-manifest .cache/evaluation/pen-cases.json \
  --output .cache/evaluation/unused.json
python scripts/evaluation/evaluate_pen_spin.py checkpoint.pt \
  --perturbation-manifest .cache/evaluation/pen-cases.json \
  --output .cache/evaluation/pen.json
```

<a id="recording"></a>

### Video Recording

Recording uses a single environment and deterministic policy actions. It defaults to the enhanced visual scene; set `WUJI_VISUAL=original` to record the original appearance.

```bash
mkdir -p .cache/recordings

python scripts/recording/record_reorient.py checkpoint_3000.pt \
  --seconds 10 --output .cache/recordings/cube.mp4

python scripts/recording/record_pen_spin.py checkpoint_2000.pt \
  --seconds 10 --output .cache/recordings/pen.mp4
```

<a id="implementation"></a>

## Implementation

Each task assembles a backend-neutral `ManagerEnv` from a task-specific `*_env_cfg.py`. Actions, commands, observations, rewards, events, terminations, and metrics live under the task's `mdp/` directory. The original MJLab-derived physics scenes remain separate from the optional playback scenes.

- [Hand 2 asset layout](src/wuji_mxlab/assets/MODEL_VARIANTS.md)
- [Task and asset notices](src/wuji_mxlab/assets/NOTICE.md)
- [Visual asset credits](src/wuji_mxlab/assets/visual/NOTICE.md)
- [Pen-spin reference data](data/pen_spin/README.md)
- [Project notice](NOTICE)

## Acknowledgements and License

Wuji MXLab is derived from [Wuji Technology's wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab). Project code is licensed under [Apache-2.0](LICENSE). Third-party models, textures, reference data, and environment lighting retain their own licenses and notices.
