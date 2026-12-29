"""Versioned world-frame shared cube trials, independent of simulator backend."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import ASSET_DIR, load_hand_model


def quat_error_magnitude(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Sign-invariant SO(3) distance without a simulator/framework dependency."""
    distance = torch.minimum((a - b).norm(dim=-1), (a + b).norm(dim=-1))
    return 4.0 * torch.asin((distance / 2.0).clamp(0.0, 1.0))


def random_quat_from_uniform(samples: torch.Tensor) -> torch.Tensor:
    u, v, w = samples.unbind(-1)
    return torch.stack(
        (
            torch.sqrt(1 - u) * torch.sin(2 * math.pi * v),
            torch.sqrt(1 - u) * torch.cos(2 * math.pi * v),
            torch.sqrt(u) * torch.sin(2 * math.pi * w),
            torch.sqrt(u) * torch.cos(2 * math.pi * w),
        ),
        dim=-1,
    )


SCHEMA = "wuji-hand2-cube-cases-v1"


@dataclass(frozen=True)
class EvaluationCases:
    case_ids: tuple[str, ...]
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    object_pose: torch.Tensor
    object_linvel: torch.Tensor
    object_angvel: torch.Tensor
    goal_quat: torch.Tensor
    sha256: str

    @property
    def num_cases(self) -> int:
        return len(self.case_ids)


def generate_cases(path: Path, count: int = 100, seed: int = 20261129) -> None:
    """Sample once; backends must load these values rather than resampling."""
    if count < 1:
        raise ValueError("count must be positive")
    rng = torch.Generator().manual_seed(seed)
    hand = load_hand_model()
    meta = json.loads((ASSET_DIR / "metadata.json").read_text())
    q = torch.tensor(hand.default_joint_pos).repeat(count, 1)
    delta = -0.3 + 0.2 * torch.rand(count, 20, generator=rng)
    delta[:, 1::4] = 0
    q = (q + delta).clamp(torch.tensor(hand.lower_limits), torch.tensor(hand.upper_limits))
    pos = torch.tensor(meta["cube_initial_pos"]).repeat(count, 1)
    pos += (torch.rand(count, 3, generator=rng) * 2 - 1) * 0.01
    quat = random_quat_from_uniform(torch.rand(count, 3, generator=rng))
    goal = torch.empty_like(quat)
    pending = torch.arange(count)
    while pending.numel():
        candidate = random_quat_from_uniform(torch.rand(pending.numel(), 3, generator=rng))
        accepted = quat_error_magnitude(quat[pending], candidate) >= math.pi / 2
        goal[pending[accepted]] = candidate[accepted]
        pending = pending[~accepted]
    rows = []
    for i in range(count):
        rows.append(
            {
                "id": f"case-{i:04d}",
                "joint_pos": q[i].tolist(),
                "joint_vel": [0.0] * 20,
                "object_pose": torch.cat((pos[i], quat[i])).tolist(),
                "object_linvel": [0.0] * 3,
                "object_angvel": [0.0] * 3,
                "goal_quat": goal[i].tolist(),
            }
        )
    payload = {
        "schema": SCHEMA,
        "seed": seed,
        "frame": "world",
        "quaternion": "xyzw",
        "units": {"position": "m", "angle": "rad", "time": "s"},
        "root_pos": meta["root_pos"],
        "root_quat_wxyz": meta["root_quat"],
        "joint_names": list(hand.joint_names),
        "cube_edge_m": 0.054,
        "cube_mass_kg": 0.120,
        "min_initial_angle_deg": 90.0,
        "cases": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def load_cases(path: str | Path) -> EvaluationCases:
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    if data["schema"] != SCHEMA or data["frame"] != "world" or data["quaternion"] != "xyzw":
        raise ValueError("Unsupported shared trial schema/frame/quaternion convention")
    if tuple(data["joint_names"]) != load_hand_model().joint_names:
        raise ValueError("Shared trial joint order differs from Hand2 model")
    meta = json.loads((ASSET_DIR / "metadata.json").read_text())
    if data["units"] != {"position": "m", "angle": "rad", "time": "s"}:
        raise ValueError("Unsupported case units")
    if data["cube_edge_m"] != 0.054 or data["cube_mass_kg"] != 0.120:
        raise ValueError("Case physical object differs from nominal comparison scene")
    for key, expected in (("root_pos", meta["root_pos"]), ("root_quat_wxyz", meta["root_quat"])):
        if not torch.allclose(torch.tensor(data[key]), torch.tensor(expected), atol=1e-7, rtol=0):
            raise ValueError(f"Case {key} differs from fixed installation")
    rows = data["cases"]
    ids = tuple(row["id"] for row in rows)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Cases must be nonempty with unique ids")

    def tensor(key: str, width: int) -> torch.Tensor:
        result = torch.tensor([row[key] for row in rows], dtype=torch.float32)
        if result.shape != (len(rows), width) or not torch.isfinite(result).all():
            raise ValueError(f"Invalid case tensor: {key}")
        return result

    pose, goal = tensor("object_pose", 7), tensor("goal_quat", 4)
    for quat in (pose[:, 3:], goal):
        if not torch.allclose(quat.norm(dim=-1), torch.ones(len(rows)), atol=1e-5):
            raise ValueError("Case quaternions must be normalized")
    if (quat_error_magnitude(pose[:, 3:], goal) < math.pi / 2 - 1e-6).any():
        raise ValueError("Shared trials require at least 90 degree initial goal angle")
    return EvaluationCases(
        ids,
        tensor("joint_pos", 20),
        tensor("joint_vel", 20),
        pose,
        tensor("object_linvel", 3),
        tensor("object_angvel", 3),
        goal,
        hashlib.sha256(raw).hexdigest(),
    )
