# Wuji Hand 2 Training Results Showcase

[Cube Reorientation](https://motphys.github.io/wuji-mxlab/#cube) · [Multi-axis Pen Spin](https://motphys.github.io/wuji-mxlab/#pen)

The page shows pre-recorded policy videos and experiment data. It does not run simulation in the browser.

## Local viewing

Open `index.html` directly in a browser, or serve the entire `web/` directory with any static file server. The page has no backend, build step, CDN, or remote-font dependency. Videos are H.264 MP4 files. Charts support pointer input, touch, and left/right keyboard navigation.

## GitHub Pages deployment

On the first release, open **Settings → Pages → Build and deployment** and set **Source** to **GitHub Actions**. Later pushes to `main` that change `web/` or the [workflow](../.github/workflows/pages.yml) deploy the page automatically. You can also run **Actions → Deploy training results** manually for the `main` branch.

## Data snapshot · wuji-mjlab v2026.12.25

The page uses fixed experiment checkpoints and is not retrained when source code changes. The displayed pen policy uses three frames of pen-pose history; the default training also reads raw control-step joint velocity and does not use low-pass filtering.

Both tasks use `wuji-hand2-2-description` 2026.12.21. The three columns are MotrixLab, MJLab at the same sample budget, and MJLab at the same iteration count. The first two runs use 4,096 environments; the same-iteration run uses 8,192 cube environments and 16,384 pen environments. Cube uses 3,000 iterations and pen uses 2,000. All runs use 50 Hz control; native physics rates are 100 / 200 / 200 Hz. Cube seeds are 42; EMA coefficients are 0.40 / 0.30 / 0.30. The displayed multi-axis pen policy uses seed 1, sampling kernel K=5, and recipe 03 clip_007.

`showcase/results.js` records the three independent curves, checkpoint SHA-256 values, and evaluation details. The time axis uses event time relative to each run's start; every 10 iterations uses the mean of scalar values recorded over the latest 50 iterations. MotrixLab timing runs from run-directory creation to the final training log; MJLab timing runs from process start to exit. Throughput is total samples divided by elapsed time, and GPU memory is the maximum value sampled every 250 ms.

Cube cases are paired by `(split, id)`; unfinished `-1` values are excluded from the completion-time distribution, while completion rate uses all cases as the denominator. Pen evaluation uses the same nine trajectories under nominal and combined conditions. Errors are weighted by valid tracking steps and stop at the first failure. The two engines use their native simulation steps; frame-by-frame phase equivalence was not verified.
