"""Shared SO(3) integration for a free rigid object and the 20 Hand2 joints."""

from dataclasses import dataclass

import torch
from motrix_env_core.math.quaternion import conjugate, mul
from motrix_env_core.math.rotation import quat_to_mat
from motrix_rl_supermimic.world_state import StateRepresentation

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES

DOF = len(JOINT_NAMES)
PHYSICAL = 13 + 2 * DOF


def _relative_vector(start, end):
    """Shortest rotation in the fixed task frame, invariant to either quaternion's sign."""
    relative = mul(end, conjugate(start))
    relative = torch.where(relative[..., 3:] < 0, -relative, relative)
    xyz, w = relative[..., :3], relative[..., 3:]
    sine = xyz.norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(sine.clamp_min(1e-6), w)
    scale = torch.where(sine < 1e-6, 2 / w.clamp_min(1e-6), angle / sine.clamp_min(1e-6))
    return xyz * scale


def _rotate_by_vector(start, vector):
    """Compose the task-frame increment directly, avoiding a matrix-to-quaternion conversion."""
    half = vector * 0.5
    angle = (half.square().sum(-1, keepdim=True) + 1e-12).sqrt()
    delta = torch.cat((half * (angle.sin() / angle), angle.cos()), -1)
    result = torch.nn.functional.normalize(mul(delta, start), dim=-1)
    return torch.where(result[..., 3:] < 0, -result, result)


@dataclass(frozen=True)
class HandObjectState(StateRepresentation[torch.Tensor]):
    """Predict increments in the frame of the recorded velocities.

    Both translation and rotation use wrist coordinates for the pen and world
    coordinates for the cube. No target depends on an arbitrary shaft roll.
    """

    sim_substeps: int
    size = PHYSICAL
    prediction_dim = PHYSICAL - 1
    feature_dim = PHYSICAL + 2

    def unpack(self, flat):
        return flat

    def pack(self, state):
        return state

    @staticmethod
    def _parts(state):
        return state[..., :PHYSICAL].split((3, 4, 3, 3, DOF, DOF), -1)

    def features(self, state):
        p, quat, v, w, q, qd = self._parts(state)
        rotation = quat_to_mat(quat)
        return torch.cat((p, rotation[..., :2].flatten(-2), v, w, q, qd), -1)

    def delta(self, state, next_state):
        p, quat, v, w, q, qd = self._parts(state)
        p1, quat1, v1, w1, q1, qd1 = self._parts(next_state)
        return torch.cat((p1 - p, _relative_vector(quat, quat1), v1 - v, w1 - w, q1 - q, qd1 - qd), -1)

    def _drift(self, state, next_velocities, dt):
        _, _, v, w, _, qd = state
        v1, w1, qd1 = next_velocities
        # Semi-implicit substeps use each substep's new velocity.
        new_weight = dt * (self.sim_substeps + 1) / (2 * self.sim_substeps)
        old_weight = dt - new_weight
        translation = old_weight * v + new_weight * v1
        rotation_vector = old_weight * w + new_weight * w1
        return (
            translation,
            rotation_vector,
            old_weight * qd + new_weight * qd1,
        )

    def targets(self, state, next_state, *, structured=False, dt=0.02):
        increment = self.delta(state, next_state)
        if not structured:
            return increment
        dp, dtheta, dv, dw, dq, dqd = increment.split((3, 3, 3, 3, DOF, DOF), -1)
        _, _, v1, w1, _, qd1 = self._parts(next_state)
        drift_p, drift_theta, drift_q = self._drift(self._parts(state), (v1, w1, qd1), dt)
        return torch.cat((dp - drift_p, dtheta - drift_theta, dv, dw, dq - drift_q, dqd), -1)

    def integrate(self, state, prediction, *, structured=False, dt=0.02):
        current = self._parts(state)
        p, quat, v, w, q, qd = current
        dp, dtheta, dv, dw, dq, dqd = prediction.split((3, 3, 3, 3, DOF, DOF), -1)
        v1 = v + dv
        w1 = w + dw
        qd1 = qd + dqd
        if structured:
            drift_p, drift_theta, drift_q = self._drift(current, (v1, w1, qd1), dt)
            dp = dp + drift_p
            dtheta = dtheta + drift_theta
            dq = dq + drift_q
        return torch.cat(
            (
                p + dp,
                _rotate_by_vector(quat, dtheta),
                v1,
                w1,
                q + dq,
                qd1,
            ),
            -1,
        )

    def error(self, pred, truth):
        return self.delta(truth, pred)

    def error_floor(self, device):
        return torch.tensor(
            (0.003,) * 3 + (0.005,) * 3 + (0.02,) * 3 + (0.05,) * 3 + (0.003,) * DOF + (0.05,) * DOF,
            dtype=torch.float32,
            device=device,
        )
