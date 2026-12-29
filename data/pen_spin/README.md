# Pen-spin reference data

This directory contains the recipes, clip catalogs and NPZ reference trajectories
needed by the pen-spin tasks. They are tracked directly in Git, so cloning the
repository supplies the training references without a separate download.

The five reference families contain 40 clips in total. Catalogs record each NPZ
SHA-256 and the reference frame interval (0.02 seconds). Preserve filenames and
contents: the task loader verifies the catalog hashes before use.

Data provenance: the Wuji pen-spin reference dataset distributed with
[wuji-technology/wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab),
including its v2026.12.8 release asset bundle. The existing local reference copy
was verified byte-for-byte against the original project's installed clip copy
before being added. No trajectories were regenerated or modified.

## Upstream attribution

Copyright 2026 Wuji Technology Co., Ltd. The original [Apache-2.0 license](LICENSE-source)
and [upstream NOTICE](NOTICE-source) are reproduced unchanged from Wuji-MJLab
v2026.12.8 for attribution.

**“This product” in the upstream NOTICE refers to Wuji-MJLab, not Wuji-MXLab.**
The software listed there describes the upstream distribution, not the packages
bundled with or required by this project. See the [Wuji-MXLab NOTICE](../../NOTICE)
for project attribution and [pyproject.toml](../../pyproject.toml) for dependencies.

Model assets, checkpoints, training logs and generated evaluation files are not
part of this reference dataset. Other data directories remain ignored.
