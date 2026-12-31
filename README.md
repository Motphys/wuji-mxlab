# Wuji MXLab

**[Training Results](https://motphys.github.io/wuji-mxlab/)** · [Multi-axis Pen Spin](https://motphys.github.io/wuji-mxlab/#pen) · [Cube Reorientation](https://motphys.github.io/wuji-mxlab/#cube) · [SuperMimic Results](#supermimic-on-wuji-hand-2) · [Quick Start](#quick-start)

Wuji MXLab implements Wuji Hand 2 dexterous manipulation tasks on [MotrixLab](https://github.com/Motphys/MotrixLab) and MotrixSim. The 50 Hz tasks use APPO by default. Cube reorientation and continuous multi-axis pen spinning also support SuperMimic. This repository contains simulation training and evaluation only; it does not include Hand 1 or hardware deployment.

## Migration Results: MotrixLab vs. MJLab

In the three-way comparison, MotrixLab completed **200/200 cube trials and 18/18 multi-axis pen trajectories**. Compared with MJLab at the same sample budget, training time was reduced by **71.6%** for cube reorientation and **67.4%** for pen spinning. Click the chart to view policy videos, interactive training curves, and per-case results.

[![Training performance comparison](web/showcase/training-comparison.png)](https://motphys.github.io/wuji-mxlab/)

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

## SuperMimic on Wuji Hand 2

The current pen world model uses 507 inputs, up from 214 in the earlier APPO comparison below. The pen benchmarks below predate the current UTD and action difference penalty. The fixed-case protocol is unchanged. With the previous 3/16 pen configuration on one RTX 4090, the first saved EMA to complete all 18 pen cases and match or improve all eight published APPO error measurements took **0:09:27**. The 4/20 cube repeat completed **195/200** trials. [Per-case results and compiler settings](web/showcase/supermimic-defaults.json)

**How to read the benchmark rounds.** These measurements used the previous 512-environment recipes with 3/16 supervised/imagined steps for pen and 4/20 for cube. Both [current training recipes](#train) use 2,048 environments, 8 supervised transitions and 32 imagined steps. One reporting round is one APPO iteration or a group of consecutive SuperMimic updates. Both methods have 2,000 rounds for pen and 3,000 for cube. Each method collects a different number of real control steps per round. The SuperMimic trainer, logs and checkpoint names still count individual updates. [Round counts, native counters and rates (CSV)](web/showcase/supermimic-rounds.csv)

| Task | Rounds | APPO steps/round | SuperMimic steps/round | SuperMimic updates/round | Total SuperMimic updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multi-axis pen | 2,000 | 4,096 × 40 = 163,840 | 512 × 8 = 4,096 | 8 | 16,000 |
| Cube | 3,000 | 4,096 × 50 = 204,800 | 512 × 6 = 3,072 | 6 | 18,000 |

The benchmark totals include 15,872 extra replay warmup steps per run. The 32nd batch of 512 transitions earns the first update, so only the first 31 batches count separately. This gives **8,207,872** real steps for pen and **9,231,872** for cube. Use rounds per second to compare progress through each schedule and real steps per second to compare end-to-end throughput, including startup and compilation.

<details>
<summary>Compilation benchmarks with the previous configurations</summary>

These benchmarks used 512 environments, two compiled loss kernels, compiled world model normalization and three CUDA Graphs. The five-switch runs additionally compile the policy observation and value heads. Each task uses the same seed and training schedule across settings.

![Three and five local compilation switches on a single RTX 4090](web/showcase/supermimic-defaults.png)

| Training run | Rounds | Elapsed | Real steps/s | Rounds/s | Updates/s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pen · three switches | 2,000 | 0:10:42 | 12,789 | 3.116 | 24.930 | 3.66 |
| Pen · five switches | 2,000 | 0:10:48 | 12,658 | 3.084 | 24.675 | 3.66 |
| Cube · three switches | 3,000 | 0:12:51 | 11,977 | 3.892 | 23.353 | 3.46 |
| Cube · five switches | 3,000 | 0:09:02 | 17,030 | 5.534 | 33.204 | 3.38 |

Elapsed time includes startup and compilation. The cube runs shown in the chart ran sequentially on the same server, three switches first, sharing a compiler cache. The first 100 cube updates took 308.9 s and 86.3 s. From update 200 to 18,000 the two runs averaged 39.23 and 39.39 updates/s. The pen runs used separate jobs. In separate 800-update checks with the order reversed, rates after update 200 were 37.65 and 36.15 updates/s for pen, 37.20 and 36.44 for cube, listed in three / five order. Single asynchronous runs cannot isolate a compiler effect on convergence.

**Multi-axis pen.** Each row uses the EMA at that update from the same 16,000-update three-switch run. The 5 ms evaluation uses the same nine multi-axis trajectories with and without combined perturbations. The last two columns give nominal / combined maxima. The APPO comparison requires 9/9 in both groups and both mean and maximum position and shaft errors no higher than the published values in each group. APPO does not record a separate evaluation timestep.

| Round | Update | Elapsed | Nominal | Combined | Maximum position (mm) | Maximum shaft error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 875 | 7,000 | 0:06:56 | 9/9 · 5.94 mm · 4.59° | 9/9 · 6.16 mm · 4.54° | 25.61 / 24.89 | 28.22° / 27.82° |
| 1,625 | 13,000 | 0:09:27 | 9/9 · 4.99 mm · 3.38° | 9/9 · 5.04 mm · 3.38° | 21.68 / 25.26 | 26.29° / 30.12° |
| 1,750 | 14,000 | 0:09:51 | 9/9 · 4.62 mm · 3.46° | 9/9 · 4.82 mm · 3.47° | 17.28 / 17.00 | 23.51° / 23.96° |
| 2,000 | 16,000 | 0:10:42 | 9/9 · 4.81 mm · 3.32° | 9/9 · 5.02 mm · 3.34° | 26.50 / 23.45 | 31.22° / 28.95° |

The 14,000-update EMA also passed both groups at 10 ms. In the 5 ms nominal group, 7–10 Hz fingertip displacement was 1.35 mm RMS at update 14,000, 1.50 mm at update 16,000 and 2.01 mm for the original 214-input model. We used forward kinematics on the measured joints and Hann-windowed power per clip, weighted by executed steps.

The five-switch policy completed both groups at update 16,000 but reached 59.61° on clip 009 at control step 587. With CPU compilation enabled, its nominal maximum was 20.97°. The tables use CPU evaluation with `TORCH_COMPILE_DISABLE=1`, matching the earlier comparison.

**Cube reorientation.** Each policy averages the EMA parameters at updates 14,000, 16,000 and 18,000 in FP64 and keeps the last normalization statistics. All four exports use the same two fixed sets of 100 cases. Times are means over successes. The three-switch repeat had a large value loss spike at update 4,500. Its individual EMA fell from 78/100 common cases at update 4,000 to 0/100 at 6,000 and 8,000, then recovered to 100/100 at 14,000. The first five-switch run regressed late, from 100/100 at 16,000 to 9/100 at 18,000. Both settings showed instability.

| Run | Common | Holdout | All trials |
| --- | ---: | ---: | ---: |
| Three switches · earlier run | 100/100 · 1.433 s | 100/100 · 1.464 s | 200/200 · 1.448 s |
| Five switches · first run | 95/100 · 3.035 s | 97/100 · 3.446 s | 192/200 · 3.243 s |
| Three switches · paired repeat | 98/100 · 1.915 s | 97/100 · 1.946 s | 195/200 · 1.930 s |
| Five switches · paired repeat | 100/100 · 1.616 s | 98/100 · 1.588 s | 198/200 · 1.602 s |

</details>

### Earlier APPO comparison

The following charts and videos use the earlier SuperMimic runs and the 214-input pen world model.

The exported SuperMimic policies completed **200/200 cube trials**, **9/9 nominal pen trajectories** and **9/9 pen trajectories with combined perturbations**. On one RTX 4090, SuperMimic used 2.5% of APPO's real samples for pen spinning and 1.5% for cube reorientation. Total training time decreased by 59.2% for pen spinning and 74.2% for cube reorientation. APPO processed more real steps per second. SuperMimic used fewer real steps to reach full completion on both tasks. [Training metrics and per-case results](web/showcase/supermimic-results.json)

![APPO and SuperMimic training time, real simulation throughput, sample count and peak GPU memory](web/showcase/supermimic-training.png)

| Run | Envs | Rounds | Real steps/round | Real steps | Time | Steps/s | Rounds/s | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cube · APPO | 4,096 | 3,000 | 204,800 | 614,400,000 | 0:49:23 | 207,373 | 1.013 | 3.34 |
| Cube · SuperMimic | 512 | 3,000 | 3,072 | 9,231,872 | 0:12:43 | 12,099 | 3.932 | 3.46 |
| Multi-axis pen · APPO | 4,096 | 2,000 | 163,840 | 327,680,000 | 0:23:21 | 233,838 | 1.427 | 3.67 |
| Multi-axis pen · SuperMimic | 512 | 2,000 | 4,096 | 8,207,872 | 0:09:31 | 14,373 | 3.502 | 3.21 |

APPO numbers come from [the published runs](web/showcase/results.js) on an EPYC 9J14. SuperMimic used motrix-pipeline with CPU simulation on EPYC 7A23 and GPU learning. Each run used one RTX 4090, seed 42 for cube or 1 for pen, and 50 Hz control. Training time spans run-directory creation through the last learner log, including startup and compilation. It excludes queuing, staging, policy export and evaluation. Peak memory was sampled every 250 ms for APPO and every second for SuperMimic. Sample counts exclude imagined steps. Update sizes differ across algorithms, so compare elapsed time alongside the fixed-case scores.

![Success counts, time to successful reorientation and step-weighted pen errors](web/showcase/supermimic-evaluation.png)

| Cube Reorientation · 10 s | Multi-axis Pen Spin · `clip_007` · 20.32 s |
| --- | --- |
| [![SuperMimic cube preview](web/showcase/supermimic-cube.gif)](web/showcase/supermimic-cube.mp4) | [![SuperMimic pen preview](web/showcase/supermimic-pen.gif)](web/showcase/supermimic-pen.mp4) |

Click either preview for the full recording. Both show the exported policies. The pen completed the entire clip without a failure. The videos use the recording scripts’ default 10 ms physics step.

| Fixed cases | APPO completed | APPO time or error | SuperMimic completed | SuperMimic time or error |
| --- | ---: | ---: | ---: | ---: |
| Cube · common | 100/100 | 1.522 s | 100/100 | 1.433 s |
| Cube · holdout | 100/100 | 1.524 s | 100/100 | 1.464 s |
| Cube · all | 200/200 | 1.523 s | 200/200 | 1.448 s |
| Pen · nominal | 9/9 | 5.11 mm · 4.33° | 9/9 | 4.82 mm · 3.51° |
| Pen · combined | 9/9 | 5.53 mm · 4.49° | 9/9 | 4.98 mm · 3.56° |

Cube times average successful trials only. Each trial allows 14 seconds and requires 13 consecutive control steps below 0.2 rad. Pen entries give mean position and directed shaft errors, weighted by executed steps up to the first failure. The 18-case manifest matches the published APPO run. SuperMimic uses the repository evaluator’s default 5 ms physics step. The published APPO data identify the 10 ms training step but do not record a separate evaluation step.

<details>
<summary>Checkpoint progression and sensitivity to physics step size</summary>

Each entry gives the update and number of successes for that checkpoint’s exponential moving average (EMA). The pen results and videos use a single policy, the last EMA at update 16,000. For the cube, we average the parameters of the last three scheduled EMAs (updates 14,000, 16,000, 18,000) in FP64, keeping the last normalization statistics. Each exported policy is fixed for all cases.

* Cube, common cases out of 100 — 4,000 (72) · 6,000 (98) · 8,000 (100) · 10,000 (100) · 12,000 (99) · 14,000 (100) · 16,000 (99) · 18,000 (100).
* Pen, nominal clips out of nine — 1,000 (0) · 2,000 (3) · 3,000 (7) · 4,000 (8) · 5,000 (8) · 6,000 (7) · 7,000 (8) · 8,000 (8) · 9,000 (8) · 10,000 (9) · 11,000 (9) · 12,000 (9) · 13,000 (9) · 14,000 (9) · 15,000 (9) · 16,000 (9).

In this run the first pen checkpoint to complete all 18 cases at 5 ms was update 11,000 (7 min 32 s). The combined case for clip 008 failed again at updates 13,000 and 14,000. Updates 15,000 and 16,000 completed both groups at both physics steps. Update 15,000 (9 min 7 s) was the first saved policy to pass all 18 cases at 5 ms with both mean tracking errors below the APPO values in each group.

A second run with the identical settings and seed finished in 9 min 27 s. Its last EMA also completed both groups at 5 ms (4.98 / 5.42 mm and 3.61° / 3.72°). At 10 ms it completed nine nominal and eight combined cases. Clip 008 failed at step 488 in the combined group. Both runs used asynchronous collection. The JSON includes the second run under `pen.sameSeedRepeat`.

We selected the cube configuration on the common cases and evaluated the exported policy on the holdout cases. The last individual cube EMA completed 100/100 common cases in 1.4982 s on average.

Each row below uses the EMA at the indicated update on all 18 pen cases. The first figure in each error pair is nominal and the second includes the combined perturbations. The main comparison uses the evaluator's default 5 ms physics step. The 10 ms checks use the training and recording step. Both step sizes use 50 Hz control.

| Round | Update | Elapsed | Physics step | Nominal | Combined | Position (mm) | Shaft (°) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 125 | 1,000 | 0:03:44 | 5 ms | 0/9 | 0/9 | 9.85 / 12.57 | 14.33 / 11.33 |
| 250 | 2,000 | 0:04:07 | 5 ms | 3/9 | 4/9 | 9.21 / 11.60 | 9.27 / 8.43 |
| 375 | 3,000 | 0:04:29 | 5 ms | 7/9 | 7/9 | 7.86 / 8.63 | 6.62 / 6.83 |
| 500 | 4,000 | 0:04:52 | 5 ms | 8/9 | 8/9 | 7.46 / 7.71 | 5.83 / 5.90 |
| 625 | 5,000 | 0:05:14 | 5 ms | 8/9 | 8/9 | 7.24 / 7.71 | 5.51 / 5.48 |
| 750 | 6,000 | 0:05:36 | 5 ms | 7/9 | 8/9 | 6.72 / 6.94 | 5.15 / 4.97 |
| 875 | 7,000 | 0:05:59 | 5 ms | 8/9 | 9/9 | 6.64 / 6.99 | 4.43 / 4.61 |
| 1,000 | 8,000 | 0:06:21 | 5 ms | 8/9 | 8/9 | 6.35 / 6.98 | 4.28 / 4.53 |
| 1,125 | 9,000 | 0:06:44 | 5 ms | 8/9 | 8/9 | 6.19 / 6.70 | 4.06 / 4.07 |
| 1,250 | 10,000 | 0:07:06 | 5 ms | 9/9 | 8/9 | 5.30 / 5.72 | 3.87 / 3.92 |
| 1,375 | 11,000 | 0:07:32 | 5 ms | 9/9 | 9/9 | 5.33 / 5.70 | 3.82 / 3.97 |
| 1,500 | 12,000 | 0:07:55 | 5 ms | 9/9 | 9/9 | 5.18 / 5.91 | 3.58 / 3.93 |
| 1,625 | 13,000 | 0:08:19 | 5 ms | 9/9 | 8/9 | 5.19 / 5.63 | 3.74 / 3.93 |
| 1,750 | 14,000 | 0:08:43 | 5 ms | 9/9 | 8/9 | 5.10 / 5.45 | 3.82 / 3.82 |
| 1,875 | 15,000 | 0:09:07 | 5 ms | 9/9 | 9/9 | 4.94 / 5.23 | 3.58 / 3.64 |
| 2,000 | 16,000 | 0:09:31 | 5 ms | 9/9 | 9/9 | 4.82 / 4.98 | 3.51 / 3.56 |
| 1,375 | 11,000 | 0:07:32 | 10 ms | 9/9 | 9/9 | 5.18 / 5.32 | 3.67 / 3.67 |
| 1,500 | 12,000 | 0:07:55 | 10 ms | 9/9 | 9/9 | 4.89 / 5.51 | 3.48 / 3.66 |
| 1,875 | 15,000 | 0:09:07 | 10 ms | 9/9 | 9/9 | 5.04 / 5.24 | 3.54 / 3.62 |
| 2,000 | 16,000 | 0:09:31 | 10 ms | 9/9 | 9/9 | 4.73 / 4.92 | 3.46 / 3.47 |

</details>

[Migration from Wuji-MJLab](#migration) · [Quick Start](#quick-start) · [Policy Playback](#playback) · [Evaluation](#evaluation) · [Video Recording](#recording) · [Implementation](#implementation)

<a id="migration"></a>

## Migration from Wuji-MJLab

**Pen spinning defaults to the 03 continuous multi-axis recipe, matching Wuji-MJLab v2026.12.25.** The actor keeps the latest three pen-pose frames to handle finger handoffs. Use the `-single-axis` suffix for the single-axis recipe.

| Wuji-MJLab | MXLab |
| --- | --- |
| `WujiHand2_Reorient` | `task=wuji-hand2-reorient/motrix.appo` |
| `WujiHand2_PenSpin` · 03 multi-axis | `task=wuji-hand2-pen-spin/motrix.appo` |
| PenSpin · 01 single-axis | `task=wuji-hand2-pen-spin-single-axis/motrix.appo` |

The original project uses RSL-RL PPO. The default recipes here use Motrix APPO. The task mapping does not imply identical hyperparameters, and original checkpoints are not directly compatible with MXLab.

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

# SuperMimic with 2,048 environments, 18,000 updates for cube and 10,000 for pen
mxlab train task=wuji-hand2-reorient-supermimic/motrix.supermimic
mxlab train task=wuji-hand2-pen-spin-supermimic/motrix.supermimic

# Single-axis pen spin: same APPO configuration, 01 reference recipe
mxlab train task=wuji-hand2-pen-spin-single-axis/motrix.appo
```

SuperMimic uses the MotrixLab world model and learner already installed with this project. The collectors use the same Wuji environments, actions, randomization, and reward terms as APPO. The policy receives the current goal in a separate input. Pen uses 78 features plus the 89-value motion command, including the native three-frame camera history in the 78 features. Cube uses 63 features plus the six-dimensional orientation error. The SuperMimic actor is feedforward. The cube actor uses a tanh output to keep the action fed back to the next observation within the servo range. The APPO cube actor retains its GRU.

Both SuperMimic recipes use CUDA Graphs for the actor loss, world model loss and critic step. They enable `compile_actor_kernel`, `compile_wm_kernel` and `compile_wm_norms`. Both tasks set `overlap_wm: true`. On CUDA the policy uses a snapshot from the start of the update while the world model trains on a separate stream. The policy observation and value heads use eager execution. To reproduce the five-switch comparison, append `algo.trainer.compile_policy_observation=true algo.trainer.compile_value_heads=true` to either training command. MotrixLab 0.6.0 requires the global `compile` and `compile_wm` switches to stay off while either loss graph is enabled.

Both tasks default to `wm_window=8` and `horizon=32`. The pen task uses `utd=0.4` and a linear output layer. The last 20 actor features contain the previous raw action. The critic and the combined first- and second-difference penalty (weight `-0.5`) also use raw actions. Collection adds exploration noise with standard deviation 0.04. Imagination runs the deterministic policy. The servo keeps its EMA coefficient of 0.5. Playback and evaluation still use the processed servo residual for experimental checkpoints marked `ema_residual_feedback=true`.

The pen policy outputs 20 raw joint residuals. Its world model keeps both these residuals and the servo offset. It also receives 257 simulator parameters and 36 force and torque components for the pen and five fingertips. This brings the dynamics input to 507 values. These extra inputs are private to the world model. They require no extra sensors during playback.

Supervised windows use the wrench applied at each tick, including the shaft torque limit. Imagination carries active pulses forward until their timers expire and approximates the pen pulse by decaying the initial clipped wrench. It does not generate new disturbances inside the rollout.

<details>
<summary>SuperMimic supervision and imagination horizons</summary>

MotrixLab samples consecutive simulator transitions for world model training. `wm_window` sets the maximum number of supervised transitions per sample. The replay mask excludes steps beyond an episode boundary. `horizon` controls how many steps the policy takes in the learned model before the critic supplies a value estimate.

Pen and cube default to 8 supervised transitions and 32 imagined steps. At 50 Hz these span 160 ms and 640 ms. Each world model update uses 10 batches of 2,048 windows (163,840 predicted transitions before masking). Each policy update uses 1,024 rollouts (32,768 imagined steps). These settings match the [Dex5s window and batch sizes](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/blob/main/config.json#L45-L63). Wuji uses 2,048 training environments and a world model width of 768. Including warmup, pen collects 51,263,488 real control steps in 10,000 updates (2.5 collection batches per update on average after warmup) and cube collects 36,927,488 in 18,000 updates. The first 50 cube updates train only the world model.

To reproduce the earlier 32/8 pen experiment, run

```bash
mxlab train task=wuji-hand2-pen-spin-supermimic/motrix.supermimic \
  num_envs=512 algo.trainer.iterations=16000 algo.trainer.wm_window=32 algo.trainer.wm_batches=2 algo.trainer.wm_batch=512 \
  algo.trainer.horizon=8
```

The 32/8 run used the same 512 environments, 16,000 updates and seed as the 3/16 run. It used MotrixLab’s full-window loss with two batches of 512 windows per update (32,768 transitions before masking). The 3/16 run used seven batches of 1,536 (32,256 transitions). On one RTX 4090, 32/8 took 16 min 45 s including the first 659 s for startup and 100 updates. Its final EMA completed 0/9 nominal and 0/9 combined cases at 5 ms. See `pen.supervision32Imagination8` in the [results](web/showcase/supermimic-results.json).

The original SuperMimic [world model learner](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/learners/wm_learner.py) uses eight frames including the initial state, giving seven supervised transitions. Its [policy learner](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/learners/policy_learner.py) imagines 32 steps. We tested these horizons in MotrixLab with three WM batches of 1,536 windows and a policy batch of 512. This matched the 3/16 run at 32,256 supervised transitions before masking and 16,384 imagined policy steps per update. The 7/32 run took 10 min 48 s and its final EMA completed 8/9 nominal and 8/9 combined cases at 5 ms. See `pen.referenceHorizons` for all checkpoints.

Use the [rollout diagnostic](scripts/training/diagnose_supermimic.py) to compare MotrixSim and the framework’s `ActorRollout` from the same measured states. Give it a numbered training snapshot containing `wm`. It uses that snapshot’s `pi_avg` by default. Pass an exported policy with `--actor` to use its `pi` weights instead. Keep each snapshot in `checkpoints/` and the corresponding `task_config.yaml` one directory above it.

```bash
python scripts/training/diagnose_supermimic.py /path/to/pen/checkpoints/policy_0016000.pt --output pen-rollout.json
python scripts/training/diagnose_supermimic.py /path/to/pen-32-8/checkpoints/policy_0016000.pt \
  --actor /path/to/pen/checkpoints/policy_ema.pt --output paired-rollout.json
```

The diagnostic uses 10 ms physics, 50 Hz control and training randomization. It checks the first action and excludes windows from the first terminal transition onward. For paired comparisons, compare `transitions_sha256` across world model layouts. The full `real_rollout_sha256` also includes the replay context. The diagnostic automatically recognizes the original 214-input pen model. The following measurements predate the added physics inputs. With the 3/16 policy fixed and 742 valid segments at step eight, position error against MotrixSim was 2.94 mm for its own model and 8.30 mm for 32/8. Contact F1 was 0.894 and 0.757, respectively. Both models run closed loop using their own predicted contacts after the first action. The first model trained with that policy. These diagnostics are separate from fixed-case tracking scores.

</details>

Training outputs are written to `runs/`, including TensorBoard logs, task configuration, metadata, and checkpoints.

<a id="playback"></a>

### Policy Playback

```bash
mxlab play env=wuji-hand2-reorient
mxlab play env=wuji-hand2-pen-spin
mxlab play env=wuji-hand2-pen-spin-single-axis
```

For SuperMimic pen playback, use the final `policy_ema.pt` produced by training. For cube, average the last three saved EMA snapshots using the same rule as the SuperMimic whole-body tracking task. The [export script](scripts/training/average_supermimic.py) takes a training run directory and prints the path to the new checkpoint. It keeps the individual snapshots.

```bash
python scripts/training/average_supermimic.py /path/to/cube --count 3
```

To reproduce a pen milestone, export the EMA stored under `pi_avg` in the numbered checkpoint. For the historical 16,000-update linear pen run with the same action penalty, pass `algo.trainer.iterations=16000 algo.trainer.utd=1.0` when training. Both schedules use `lr_decay_iters=18400`. Once the selected checkpoint is saved, the following command works even while training continues.

```bash
python scripts/training/average_supermimic.py /path/to/pen --count 1 --end-iteration 14000
mxlab play env=wuji-hand2-pen-spin-supermimic policy=/path/to/pen/checkpoints/policy_mean_0014000_0014000.pt num_envs=1
```

Use the training environment ID for playback.

```bash
mxlab play env=wuji-hand2-reorient-supermimic policy=/path/to/cube/checkpoints/policy_mean_0014000_0018000.pt num_envs=1
mxlab play env=wuji-hand2-pen-spin-supermimic policy=/path/to/pen/checkpoints/policy_ema.pt num_envs=1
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

The evaluation and recording commands support both algorithms. For SuperMimic, replace `checkpoint.pt` with `checkpoints/policy_ema.pt` for pen or the exported `checkpoints/policy_mean_*.pt` for cube. Numbered snapshots such as `policy_0002000.pt` use their live policy. The scripts restore the policy from `task_config.yaml` and run the original Wuji evaluation environment.

Continuous evaluation is not the same protocol as the fixed cases shown in the comparison table. For fixed scoring, use:

```bash
# Cube: common and holdout fixed cases
python scripts/evaluation/evaluate_reorient_trials.py checkpoint.pt \
  --cases evaluation/hand2-cube-common-v1.json \
  --output .cache/evaluation/cube-common.json
python scripts/evaluation/evaluate_reorient_trials.py checkpoint.pt \
  --cases evaluation/hand2-cube-holdout-v1.json \
  --output .cache/evaluation/cube-holdout.json

# Pen: generate and run the fixed 18-case manifest
python scripts/evaluation/evaluate_pen_spin.py \
  --create-perturbation-manifest .cache/evaluation/pen-cases.json \
  --output .cache/evaluation/unused.json
python scripts/evaluation/evaluate_pen_spin.py checkpoint.pt \
  --perturbation-manifest .cache/evaluation/pen-cases.json \
  --output .cache/evaluation/pen.json
```

The fixed pen evaluator defaults to a 5 ms physics step. To reproduce the supplementary 10 ms results, add `--sim-dt 0.01` to the last command and choose a separate output file.

The SuperMimic comparison above used CPU evaluation with `TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. Prefix the fixed-case evaluation commands with these variables when comparing against those numbers. PyTorch compilation can change numerical trajectories in closed-loop simulation. Keep these variables scoped to evaluation so training can use its compiled kernels.

<a id="recording"></a>

### Video Recording

Recording uses a single environment and deterministic policy actions. It defaults to the enhanced visual scene; set `WUJI_VISUAL=original` to record the original appearance.

```bash
mkdir -p .cache/recordings

python scripts/recording/record_reorient.py checkpoint_3000.pt \
  --seconds 10 --output .cache/recordings/cube.mp4

python scripts/recording/record_pen_spin.py checkpoint_2000.pt \
  --seconds 10 --output .cache/recordings/pen.mp4

# Reproduce the SuperMimic pen preview with the full seventh clip
python scripts/recording/record_pen_spin.py /path/to/pen/checkpoints/policy_ema.pt \
  --clip-index 6 --output .cache/recordings/supermimic-pen.mp4
```

<a id="implementation"></a>

## Implementation

Each task assembles a backend-neutral `ManagerEnv` from a task-specific `*_env_cfg.py`. Actions, commands, observations, rewards, events, terminations, and metrics live under the task's `mdp/` directory. The original MJLab-derived physics scenes remain separate from the optional playback scenes.

SuperMimic adds [pen](src/wuji_mxlab/tasks/pen_spin/supermimic) and [cube](src/wuji_mxlab/tasks/reorient/supermimic) adapters to the native task factories. The collector records the Wuji manager’s transitions. MotrixLab handles replay masks, the `WorldModel` network, normalization, multi-step loss and the `ActorRollout` policy objective. The Wuji adapters supply task-specific state terms and observation and reward functions. During imagined rollouts, the model predicts physical state changes, actuator loads, and contact feedback. The adapters reconstruct the observations and rewards and use smooth termination estimates for policy gradients.

The adapters register [object contacts](src/wuji_mxlab/tasks/supermimic/contacts.py) for the palm and four links on each finger. Each rollout starts with measured contacts. MotrixLab's `BernoulliState` supervises the 21 logits and `dynamics_probes` feeds the predicted probabilities into the next transition without rounding or detaching them. These contacts are separate from finger self-collisions and stay out of the policy observation. For pen, the dynamics model also receives the relative geometry of 20 finger segments, the raw residual and the part of the servo error determined by the reference, prior EMA, encoder bias and measured joint angles. Stochastic actuator freezes remain approximate in imagination. Evaluation uses the original simulator, hard termination checks, and fixed-case scripts.

- [Hand 2 asset layout](src/wuji_mxlab/assets/MODEL_VARIANTS.md)
- [Task and asset notices](src/wuji_mxlab/assets/NOTICE.md)
- [Visual asset credits](src/wuji_mxlab/assets/visual/NOTICE.md)
- [Pen-spin reference data](data/pen_spin/README.md)
- [Project notice](NOTICE)

## Acknowledgements and License

Wuji MXLab is derived from [Wuji Technology's wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab). Project code is licensed under [Apache-2.0](LICENSE). Third-party models, textures, reference data, and environment lighting retain their own licenses and notices.
