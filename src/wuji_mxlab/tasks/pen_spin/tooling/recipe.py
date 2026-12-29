# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Resolve group and clip filters against the validated catalog."""

from dataclasses import dataclass
from pathlib import Path

from wuji_mxlab.tasks.pen_spin.tooling.clip_store import TrackingClip, _component, _fields, _json, discover_clips


@dataclass(frozen=True)
class ResolvedRecipe:
    recipe_path: Path
    clips_root: Path
    frame_dt: float
    clips: tuple[TrackingClip, ...]


def _clip_id(value):
    if not isinstance(value, str) or len(value.split("/")) != 2:
        raise ValueError("clip ID must use group/clip form")
    group, clip = map(_component, value.split("/"))
    if clip.endswith(".npz"):
        raise ValueError("clip ID must omit .npz")
    return f"{group}/{clip}"


def resolve_recipe(
    recipe_path: str | Path, *, clips_root: str | Path | None = None, verify_clip_hashes: bool = True
) -> ResolvedRecipe:
    path = Path(recipe_path)
    payload = _json(path)
    _fields(payload, ("schema",), ("groups", "clips", "exclude_clips"))
    if payload["schema"] != "wuji_pen_spin_recipe:1":
        raise ValueError("invalid recipe schema")
    filters = {}
    for key in ("groups", "clips", "exclude_clips"):
        value = payload.get(key)
        if value is None:
            filters[key] = None
            continue
        if not isinstance(value, list) or not value:
            raise ValueError(f"{key} must be a non-empty array")
        values = [(_component(v) if key == "groups" else _clip_id(v)) for v in value]
        if len(set(values)) != len(values):
            raise ValueError(f"{key} contains duplicate IDs")
        filters[key] = set(values)
    groups, included, excluded = (filters[k] for k in ("groups", "clips", "exclude_clips"))
    if groups is None and included is None:
        raise ValueError("recipe must select groups or clips")
    if included is not None and excluded is not None:
        raise ValueError("clips and exclude_clips are mutually exclusive")
    inventory = discover_clips(clips_root, verify_hashes=verify_clip_hashes)
    for requested, available in (
        (groups, {c.group_id for c in inventory}),
        (included, {c.clip_id for c in inventory}),
        (excluded, {c.clip_id for c in inventory}),
    ):
        if requested is not None and requested - available:
            raise ValueError(f"unknown IDs: {sorted(requested - available)}")
    selected = tuple(
        c
        for c in inventory
        if (groups is None or c.group_id in groups)
        and (included is None or c.clip_id in included)
        and (excluded is None or c.clip_id not in excluded)
    )
    if not selected:
        raise ValueError("recipe resolved to zero clips")
    dts = {c.frame_dt for c in selected}
    if len(dts) != 1:
        raise ValueError("selected groups must have one common frame_dt")
    return ResolvedRecipe(path.resolve(), selected[0].npz_path.parents[1], dts.pop(), selected)
