# SPDX-License-Identifier: Apache-2.0
"""Compare fixed-case traces, not post-success or reset frames."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

DT = 0.02
WARMUP = 20
Array = NDArray[np.float64]


def rotation_distance(a: Array, b: Array) -> Array:
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return 2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1))


def high_frequency_ratio(velocity: Array) -> float:
    """Fraction of detrended joint velocity power above 10 Hz, without DC."""
    window = np.hanning(len(velocity))[:, None]
    spectrum = np.fft.rfft((velocity - velocity.mean(0)) * window, axis=0)
    power = (abs(spectrum) ** 2).sum(1)
    if len(velocity) % 2 == 0:
        power[-1] *= 0.5
    freq = np.fft.rfftfreq(len(velocity), DT)
    return float(power[freq > 10].sum() / max(power[1:].sum(), 1e-30))


def rms(x: Array) -> float:
    return float(np.sqrt(np.mean(x * x)))


def phase_metrics(z: dict[str, Array], start: int, end: int, goal: Array) -> dict[str, float]:
    """[start,end) with preceding samples for differencing, no cross-trial differences."""
    if not 2 <= start < end <= len(z["q"]):
        raise ValueError("Invalid phase boundaries")

    def diff(key: str, order: int = 1) -> Array:
        return np.diff(z[key][start - order : end], n=order, axis=0)

    q = z["q"][start - 1 : end]
    angle = rotation_distance(q, goal)
    path = rotation_distance(q[1:], q[:-1]).sum()
    net = angle[0] - angle[-1]
    v = z["joint_v"][start:end]
    tau = z["torque"][start:end]
    limits = z["limits"][start:end]
    contact = z["contact"][start:end]
    power = np.abs(tau * v).sum(1)
    if np.any(limits <= 0):
        raise ValueError("Missing positive actuator limits")
    usage = abs(tau) / limits
    r = dict(
        turn_deg=float(np.degrees(path)),
        efficiency=net / max(path, 1e-12),
        effective_rad_s=net / ((end - start) * DT),
        action_delta_rms=rms(diff("action")),
        action_jerk_rms=rms(diff("action", 2)),
        target_delta_abs_mean=abs(diff("target")).mean(),
        joint_vel_rms=rms(v),
        joint_acceleration_fd_rms=rms(diff("joint_v") / DT),
        torque_rms=rms(tau),
        saturation=(usage > 0.9).mean(),
        peak_power_w=power.max(),
        abs_work_j=power.sum() * DT,
        tips=contact.sum(1).mean(),
        three_plus=(contact.sum(1) >= 3).mean(),
        detach=z["detach"][start:end].mean(),
        collision=z["collision"][start:end].mean(),
    )
    if end - start >= 25:
        r["velocity_hf_ratio"] = high_frequency_ratio(v)
    for j, k in enumerate(["thumb", "index", "middle", "ring", "little"]):
        r[k] = contact[:, j].mean()
    for k, x in [
        ("torque_abs", abs(tau)),
        ("torque_ratio", usage),
        ("linear_speed", np.linalg.norm(z["vel"][start:end], axis=1)),
        ("angular_speed", np.linalg.norm(z["omega"][start:end], axis=1)),
        ("linear_acc_fd", np.linalg.norm(diff("vel") / DT, axis=1)),
        ("angular_acc_fd", np.linalg.norm(diff("omega") / DT, axis=1)),
    ]:
        r[k + "_mean"] = x.mean()
        r[k + "_max"] = x.max()
        r[k + "_p95"], r[k + "_p99"] = np.percentile(x, [95, 99])
    if not np.isfinite(list(r.values())).all():
        raise ValueError("Nonfinite phase")
    return r


def load_run(stem: Path, manifest: Path) -> list[dict[str, Any]]:
    meta = json.loads(stem.with_suffix(".json").read_text())
    cases = json.loads(manifest.read_text())["cases"]
    if (
        meta["cases_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest()
        or meta["case_ids"] != [c["id"] for c in cases]
        or meta["protocol_version"] != "wuji-hand2-common-cases-v1"
        or meta["control_steps"] != 700
        or meta["effective_timeout_s"] / meta["control_steps"] != DT
        or not meta["initial_state_verification"]["all_within_1e-5"]
        or (meta["success_threshold_rad"], meta["success_hold_steps"], meta["timeout_s"], meta["seed"])
        != (0.2, 13, 14, 101)
    ):
        raise ValueError(f"Incompatible trial protocol: {stem}")
    with np.load(stem.with_suffix(".npz")) as f:
        z = {k: x.astype(np.float64) for k, x in f.items()}
    if any(x.shape[:2] != (meta["executed_control_steps"], len(cases)) for x in z.values()):
        raise ValueError("Trace length or lane count differs from score")
    rows = []
    for i, c in enumerate(cases):
        first = meta["first_threshold_steps"][i]
        end = meta["hold_success_steps"][i]
        goal = np.array(c["goal_quat"])
        a = {k: v[:, i] for k, v in z.items()}
        q = a["q"]
        start_angle = meta["initial_goal_angles_rad"][i]
        v = np.array(c["object_pose"][3:])
        axis = v[3] * goal[:3] - goal[3] * v[:3] - np.cross(goal[:3], v[:3])
        axis *= np.sign(v @ goal)
        j = int(np.argmax(abs(axis)))
        row = dict(
            case=c["id"],
            angle_deg=np.degrees(start_angle),
            axis="XYZ"[j] + ("+" if axis[j] > 0 else "-"),
            success=int(end > 0),
            first_s=first * DT if first > 0 else None,
            complete_s=end * DT if end > 0 else None,
            within_2s=int(0 < end <= 100),
            drop=int(meta["drop_steps"][i] > 0),
            timeout=int(meta["timeout_steps"][i] > 0),
        )
        if end > 0:
            err = rotation_distance(q[:end], goal)
            hits = np.flatnonzero(err < 0.2)
            if end < 13 or not len(hits) or hits[0] + 1 != first or not (err[-13:] < 0.2).all():
                raise ValueError(f"Trace and scoring differ: {stem} {i}")
            if first > WARMUP:
                row.update(phase_metrics(a, WARMUP, first, goal))
            row["hold_delay_s"] = (end - first) * DT
            row["total_work_j"] = float(np.abs(a["torque"][:end] * a["joint_v"][:end]).sum() * DT)
            for k, val in phase_metrics(a, end - 13, end, goal).items():
                row["hold_" + k] = val
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--manifests", type=Path, default=Path("evaluation"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    p = args.folder
    trials = []
    summary = []
    paired = []
    for rep in range(1, args.repeats + 1):
        for model in ("mx", "cube", "default-cube"):
            rows = []
            for split in ("common", "holdout"):
                stem = p / (("" if rep == 1 else f"r{rep}-") + model + "-" + split)
                rows.extend(
                    dict(model=model, repeat=rep, split=split, **r)
                    for r in load_run(stem, args.manifests / f"hand2-cube-{split}-v1.json")
                )
            trials.extend(rows)
            times = [r["complete_s"] for r in rows if r["success"]]
            a = dict(
                model=model,
                repeat=rep,
                success=len(times),
                n=len(rows),
                within_2s=sum(r["within_2s"] for r in rows),
                drop=sum(r["drop"] for r in rows),
                timeout=sum(r["timeout"] for r in rows),
                mean_s=np.mean(times),
                p50_s=np.median(times),
                p90_s=np.percentile(times, 90),
                p95_s=np.percentile(times, 95),
            )
            summary.append(a)

    def common(key: str) -> set[tuple[str, str]]:
        return {(r["split"], r["case"]) for r in trials} - {(r["split"], r["case"]) for r in trials if key not in r}

    ok = common("efficiency")
    if not ok:
        raise ValueError("No shared successful post-warmup trials")
    hf = common("velocity_hf_ratio")
    for row in trials:
        row.update(paired=int((row["split"], row["case"]) in ok), paired_hf=int((row["split"], row["case"]) in hf))
    for s in summary:
        rows = [r for r in trials if r["model"] == s["model"] and r["repeat"] == s["repeat"] and r["paired"]]
        for label, group in [
            ("all", rows),
            *[(x, [r for r in rows if r["axis"] == x]) for x in ("X+", "X-", "Y+", "Y-", "Z+", "Z-")],
            *[(str(a), [r for r in rows if a <= r["angle_deg"] < a + 30]) for a in [90, 120, 150]],
        ]:
            if not group:
                continue
            o = dict(
                model=s["model"], repeat=s["repeat"], group=label, n=len(group), hf_n=sum(r["paired_hf"] for r in group)
            )
            for key in rows[0]:
                if key not in ("model", "repeat", "case", "split", "axis", "paired", "paired_hf", "velocity_hf_ratio"):
                    o[key] = np.mean([r[key] for r in group])
            if o["hf_n"]:
                o["velocity_hf_ratio"] = np.mean([r["velocity_hf_ratio"] for r in group if r["paired_hf"]])
            paired.append(o)
    write_csv(p / "trials.csv", trials)
    write_csv(p / "summary.csv", summary)
    write_csv(p / "paired.csv", paired)


if __name__ == "__main__":
    main()
