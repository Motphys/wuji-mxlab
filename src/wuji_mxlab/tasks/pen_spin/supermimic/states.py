"""Structured dynamics and replay memory for the native 50 Hz pen task."""

from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.math.quaternion import mul, rotate_inverse
from motrix_env_core.math.rotation import quat_to_mat
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.geom import GeomPairSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_rl_supermimic.world_state import (
    BernoulliState,
    DeterministicState,
    EuclideanState,
    StateTerm,
    StateTermCfg,
)

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES, LINK_NAMES

from ...supermimic.contacts import grasp_term
from ...supermimic.dynamics import DOF, PHYSICAL, HandObjectState
from ...supermimic.kinematics import HandKinematics
from ..mdp.helpers import _rotation_noise, _uniform, object_pose_wrist_local
from ..mdp.observations import ObjectPoseCameraCfg
from ..mdp.randomization import PEN_GEOMS
from ..mdp.rewards import pen_self_collision_indices
from ..motion import axis_points
from ..sensors import ACTUATOR_NAMES, FORCE_SENSOR_NAMES, PEN_CONTACT_GEOMS, SELF_CONTACT_PAIRS
from .reference import Timeline

# Published proprioception and camera history, encoder offset, camera bias,
# dropout duration and the pending one-tick camera measurement.
SENSOR = 58 + DOF + 7 + 1 + 6
CONTROL = 4 * DOF + 1


JOINTS = JointSelector(entity=None, names=JOINT_NAMES)
PEN = LinkSelector(entity=None, names="cube")
PALM = LinkSelector(entity=None, names="right_palm_link")
LINKS = LinkSelector(entity=None, names=LINK_NAMES)


@dataclass(frozen=True)
class PenState(HandObjectState):
    camera: ObjectPoseCameraCfg
    position_noise: float
    velocity_noise: float
    velocity_scale: float
    kinematics: HandKinematics
    rand = RandomSource()
    size = PHYSICAL + SENSOR

    # A cylinder's rotation about its own axis does not change its geometry.
    # Preserve axial spin for contact velocity while keeping the signed shaft
    # direction separate from the arbitrary roll coordinate.
    feature_dim = HandObjectState.feature_dim - 2

    def features(self, state):
        p, quat, v, w, q, qd = self._parts(state)
        axis = quat_to_mat(quat)[..., 0]
        spin = (w * axis).sum(-1, keepdim=True)
        return torch.cat((p, axis, v, w - spin * axis, spin, q, qd), -1)

    def error(self, pred, truth):
        # Multistep prediction loss: keep the full rigid-body state but
        # prioritize the two angular components that move the shaft endpoints.
        axis = quat_to_mat(truth[..., 3:7])[..., 0]
        dp, dr, dv, dw, hand = super().error(pred, truth).split((3, 3, 3, 3, 40), -1)

        def tilt(error):
            axial = (error * axis).sum(-1, keepdim=True) * axis
            return 2.5 * (error - axial) + 0.5 * axial

        return torch.cat((1.5 * dp, tilt(dr), dv, tilt(dw), hand), -1)

    def integrate(self, state, prediction, *, structured=False, dt=0.02):
        physical = super().integrate(state, prediction, structured=structured, dt=dt)
        return torch.cat((physical, self._sensors(state, physical)), -1)

    def views(self, state):
        # The pen and FK are already wrist-local. A stationary identity
        # palm lets the framework resolve native task queries unchanged.
        q, qd = state[..., 13:PHYSICAL].chunk(2, -1)
        origin = torch.zeros_like(state[..., :3])
        return {
            PEN.position: state[..., :3],
            PEN.quaternion: state[..., 3:7],
            PALM.position: origin,
            PALM.quaternion: torch.cat((origin, torch.ones_like(origin[..., :1])), -1),
            JOINTS.position: q,
            JOINTS.velocity: qd,
            LINKS.position: self.kinematics(q),
        }

    def _sensors(self, state, physical):
        _, history, bias, dp, dq, ticks, pending = state[..., PHYSICAL:].split((40, 18, 20, 3, 4, 1, 6), -1)
        camera = self.camera
        q, qd = physical[..., 13:].chunk(2, -1)
        q = q + bias + (self.rand.uniform_like(q) * 2 - 1) * self.position_noise
        qd = (qd + (self.rand.uniform_like(qd) * 2 - 1) * self.velocity_noise) * self.velocity_scale
        p = physical[..., :3] + dp + _uniform(self, dp, camera.noise_position_m)
        quat = mul(_rotation_noise(self, dq, camera.noise_orientation_rad), mul(dq, physical[..., 3:7]))
        points = axis_points(torch.cat((p, quat), -1), camera.radius, bounded_scale_m=camera.bounded_scale_m).flatten(
            -2
        )
        roll = self.rand.uniform_like(ticks)
        hold = torch.where(
            ticks > 0,
            (roll < camera.dropout_continue_prob) & (ticks < camera.dropout_max_ticks),
            roll < camera.dropout_enter_prob,
        )
        latest = torch.where(hold, history[..., -6:], pending)
        return torch.cat((q, qd, history[..., 6:], latest, bias, dp, dq, torch.where(hold, ticks + 1, 0), points), -1)


@configclass(kw_only=True)
class PenStateCfg(StateTermCfg):
    camera: ObjectPoseCameraCfg
    position_noise: float
    velocity_noise: float
    velocity_scale: float

    def __call__(self, ctx):
        if self.camera.lag_ticks != (1, 1) or self.camera.history_length != 3:
            raise ValueError("Expected the native three-frame camera with one tick of latency")

        def capture(
            p: torch.Tensor,
            r: torch.Tensor,
            v: torch.Tensor,
            w: torch.Tensor,
            q: torch.Tensor,
            qd: torch.Tensor,
            palm_p: torch.Tensor,
            palm_r: torch.Tensor,
        ) -> torch.Tensor:
            pose = object_pose_wrist_local(object_pos=p, object_quat=r, palm_pos=palm_p, palm_quat=palm_r)
            return torch.cat(
                (pose, rotate_inverse(palm_r, v), rotate_inverse(palm_r, w), q, qd, q.new_zeros(len(q), SENSOR)), -1
            )

        return StateTerm(
            capture,
            PEN.position,
            PEN.quaternion,
            PEN.linear_velocity,
            PEN.angular_velocity,
            JOINTS.position,
            JOINTS.velocity,
            PALM.position,
            PALM.quaternion,
            representation=PenState(
                round(ctx.cfg.ctrl_dt / ctx.cfg.sim.dt),
                self.camera,
                self.position_noise,
                self.velocity_noise,
                self.velocity_scale,
                HandKinematics(ctx.commands["motion"].frame.device),
            ),
        )


@dataclass(frozen=True)
class ControlState(DeterministicState):
    alpha: float
    scale: float
    clip: tuple[float, float]
    timeline: Timeline

    @property
    def feature_dim(self):
        return 0

    def features(self, state):
        return state[..., :0]

    def advance(self, state, prediction, action, context, *, structured=False, dt=0.02):
        residual = (self.scale * action).clamp(*self.clip)
        ema = self.alpha * residual + (1 - self.alpha) * state[..., 3 * DOF : -1]
        frame = state[..., -1].long()
        following = (frame + 1).minimum(self.timeline.ends[frame])
        return torch.cat((action, state[..., : 2 * DOF], ema, following.unsqueeze(-1).float()), -1)


@configclass
class ControlCfg(StateTermCfg):
    def __call__(self, ctx):
        servo = ctx.actions["joint_pos"]
        motion = ctx.commands["motion"]

        def capture() -> torch.Tensor:
            return torch.cat(
                (
                    servo.current(),
                    servo.previous(),
                    servo.history(2),
                    servo.processed_action,
                    motion.frame[:, None].float(),
                ),
                -1,
            )

        return StateTerm(
            capture,
            representation=ControlState(
                CONTROL, servo.alpha, servo.scale, (servo.clip_low, servo.clip_high), Timeline(motion)
            ),
        )


@dataclass(frozen=True)
class LoadState(EuclideanState):
    """Predict nominal-effort ratios and integrate charge using the actual effort limits."""

    charge_s: float = 1.0
    leak_s: float = 2.0

    @property
    def prediction_dim(self):
        return DOF

    @property
    def feature_dim(self):
        return 0

    def features(self, state):
        return state[..., :0]

    def integrate(self, state, prediction, *, structured=False, dt=0.02):
        _, charge, scale = state.chunk(3, -1)
        ratio = prediction.clamp(-scale, scale)
        load = ratio.abs() / scale.clamp_min(1.0e-8)
        charge = (charge + dt * (load / self.charge_s - charge / self.leak_s)).clamp(0, 1)
        return torch.cat((ratio, charge, scale), -1)

    def delta(self, state, next_state):
        return next_state[..., :DOF]

    def error(self, pred, truth):
        return pred[..., :DOF] - truth[..., :DOF]

    def error_floor(self, device):
        return torch.full((DOF,), 0.05, device=device)


@configclass(kw_only=True)
class LoadCfg(StateTermCfg):
    charge_s: float
    leak_s: float

    def __call__(self, ctx):
        actuator = ActuatorSelector(entity=None, names=ACTUATOR_NAMES)
        # The native torque reward already declares this model query. The
        # simulator-free manager only needs the representation, never capture.
        nominal = actuator.default_force_range.resolve(ctx.model, context="pen load") if ctx.model is not None else None

        def capture(force: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
            if nominal is None:
                raise RuntimeError("Measuring actuator loads requires a simulator model")
            effort = nominal[:, 1]
            return torch.cat((force / effort, torch.zeros_like(force), limits[..., 1] / effort), -1)

        return StateTerm(
            capture,
            SensorSelector(names=FORCE_SENSOR_NAMES).values,
            actuator.force_range,
            representation=LoadState(3 * DOF, charge_s=self.charge_s, leak_s=self.leak_s),
        )


@configclass
class ContactCfg(StateTermCfg):
    def __call__(self, ctx):
        indices = pen_self_collision_indices()

        def capture(pairs: torch.Tensor) -> torch.Tensor:
            found = (pairs[:, indices] > 0).any(-1).reshape(-1, 5, 4)
            return torch.cat((found[:, :, :2], found[:, :, 2:].any(-1, keepdim=True)), 2).flatten(1).float()

        return StateTerm(
            capture,
            GeomPairSelector(pairs=SELF_CONTACT_PAIRS).colliding,
            representation=BernoulliState(15, loss_weight=0.1 / 15, initial_logit=-4.0),
        )


@configclass
class GraspCfg(StateTermCfg):
    def __call__(self, ctx):
        # Query the barrel and both caps, independently of self-collisions.
        pairs = tuple((hand, pen) for hand in PEN_CONTACT_GEOMS for pen in PEN_GEOMS)
        return grasp_term(GeomPairSelector(pairs=pairs).colliding)
