# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Validate the indexed raw pen clips before loading motion data."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATA_ROOT = Path(__file__).resolve().parents[5] / "data/pen_spin"


@dataclass(frozen=True)
class TrackingClip:
    clip_id: str
    group_id: str
    npz_path: Path
    sha256: str
    frame_dt: float


def _fields(payload, required, optional=()):
    if not isinstance(payload, dict):
        raise ValueError("JSON entry must be an object")
    if set(payload) - set(required) - set(optional) or set(required) - set(payload):
        raise ValueError(f"unknown or missing fields: {sorted(payload)}")


def _component(value):
    if not isinstance(value, str) or not value or value in (".", "..") or any(c in value for c in ("/", "\\", "\x00")):
        raise ValueError("ID must be a path-safe component")
    return value


def _file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular non-symlink file: {path}")
    return path


def _json(path: Path) -> dict[str, Any]:
    # Any is confined to untrusted JSON parsing and validation below.
    payload = json.loads(_file(path).read_text())
    if not isinstance(payload, dict):
        raise ValueError("JSON entry must be an object")
    return payload


def discover_clips(clips_root: str | Path | None = None, *, verify_hashes: bool = True) -> tuple[TrackingClip, ...]:
    root = Path(clips_root) if clips_root is not None else DATA_ROOT / "rawdata/clips"
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"expected real clip directory: {root}")
    clips = []
    for group in sorted(root.iterdir()):
        if group.is_symlink():
            raise ValueError(f"catalog symlink: {group}")
        if not group.is_dir():
            continue
        index = _json(group / "index.json")
        _fields(index, ("schema", "group_id", "group_name", "frame_dt", "clip_count", "clips"))
        if index["schema"] != "wuji_pen_spin_clips:1" or _component(index["group_id"]) != group.name:
            raise ValueError(f"invalid clip index schema/group: {group}")
        if not isinstance(index["group_name"], str) or not index["group_name"]:
            raise ValueError("group name must be non-empty")
        dt = index["frame_dt"]
        if isinstance(dt, bool) or not isinstance(dt, (float, int)) or not math.isfinite(dt) or dt <= 0:
            raise ValueError("frame_dt must be finite and positive")
        entries = index["clips"]
        if (
            not isinstance(entries, list)
            or not entries
            or type(index["clip_count"]) is not int
            or index["clip_count"] != len(entries)
        ):
            raise ValueError("clip_count must match a non-empty clips array")
        indexed = set()
        for entry in entries:
            _fields(entry, ("clip_id", "file", "sha256"))
            cid, filename = _component(entry["clip_id"]), _component(entry["file"])
            sha = entry["sha256"]
            if filename != cid + ".npz" or filename in indexed:
                raise ValueError("invalid filename or duplicate clip")
            if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise ValueError("invalid SHA-256")
            path = _file(group / filename)
            if verify_hashes and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError(f"clip SHA-256 mismatch: {path}")
            indexed.add(filename)
            clips.append(TrackingClip(f"{group.name}/{cid}", group.name, path.resolve(), sha, float(dt)))
        for path in group.iterdir():
            if path.is_symlink():
                raise ValueError(f"catalog symlink: {path}")
        if indexed != {p.name for p in group.glob("*.npz")}:
            raise ValueError(f"clip index/files mismatch: {group}")
    if not clips:
        raise ValueError("clip catalog is empty")
    return tuple(clips)
