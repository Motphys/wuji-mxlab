"""Cube replay, the residual servo and the in-hand goal state machine."""

from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.math.quaternion import mul, rotate_inverse, rotate_vector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_env_core.sim.selection.site import SiteSelector
from motrix_rl_supermimic.world_state import EuclideanState, StateTerm, StateTermCfg

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES
from wuji_mxlab.utils.curriculum import linear_progress, ramp_bounds

from ...supermimic.contacts import grasp_term
from ...supermimic.dynamics import PHYSICAL, HandObjectState
from ...supermimic.kinematics import HandKinematics
from ..math import quat_error_magnitude, random_quat_from_uniform
from ..mdp import observations as obs
from ..mdp.actions import JointPositionOffsetEMAAction
from ..mdp.commands import InHandReorientCommand
from ..sensors import GEOMS, contact_found

# Value terms retain three samples independently in Manager's term-major order.
HISTORY = (20, 20, 3, 6, 20, 20, 20, 15)
HISTORY_SIZE = 3 * sum(HISTORY)
VALUE_SIZE = HISTORY_SIZE + 41
# Episode step, global step, hold, window, hold reward, successes, cage count,
# outside flag, hold snapshot for the reward, damping ramp.
CLOCK_SIZE = 10
LAYOUT = (PHYSICAL, 7, 7, 4, 4, 60, 60, CLOCK_SIZE, 69, VALUE_SIZE)


CUBE = LinkSelector(entity=None, names="cube")
EFFORT = SensorSelector(names=tuple(f"force_{name}_actuator" for name in JOINT_NAMES)).values


@dataclass(frozen=True)
class Row:
    body: torch.Tensor
    palm: torch.Tensor
    tag: torch.Tensor
    goal: torch.Tensor
    reward_goal: torch.Tensor
    actions: torch.Tensor
    targets: torch.Tensor
    clock: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor

    @classmethod
    def read(cls, flat):
        return cls(*flat.split(LAYOUT, -1))


@dataclass(frozen=True)
class CubeState(HandObjectState):
    servo: JointPositionOffsetEMAAction
    command: InHandReorientCommand
    kinematics: HandKinematics
    max_outside: int
    max_episode: int
    ramp: tuple[float, float]
    joint_noise: float
    position_noise: float
    position_injection: float
    rotation_injection: float
    rotation_noise: float

    size = sum(LAYOUT)
    feature_dim = HandObjectState.feature_dim + 20 + 6 + 6 + 1
    rand = RandomSource()

    def features(self, state):
        row = Row.read(state)
        return torch.cat(
            (
                super().features(state),
                row.targets[..., :20],
                # The native critic already publishes six physics ratios and
                # the sign-invariant palm rotation. Both stay fixed within a trial.
                row.value[..., -12:],
                (row.clock[..., :1] < self.servo.warmup_step_count).float(),
            ),
            -1,
        )

    def views(self, state):
        return {CUBE.quaternion: state[..., 3:7]}

    def _targets(self, row, action):
        servo = self.servo
        target = servo.default_joint_pos + action.clamp(-1.0, 1.0) * servo.action_scale
        target = target.clamp(servo.lower_limits, servo.upper_limits)
        target = servo.ema_alpha * target + (1 - servo.ema_alpha) * row.targets[..., :20]
        return torch.where(row.clock[..., :1] < servo.warmup_step_count, servo.default_joint_pos, target)

    def _cage(self, row, body, hand):
        position = rotate_inverse(row.palm[..., 3:], body[..., :3] - row.palm[..., :3])
        lower = hand.amin(-2) - 0.01
        upper = hand.amax(-2) + 0.01
        upper[..., 1].add_(0.02)
        distance = torch.maximum(lower - position, position - upper).amax(-1)
        outside = (distance > 0).float()
        # Exact forward test with a local derivative through the boundary.
        soft = torch.sigmoid(distance / 0.002)
        outside = outside + (soft - soft.detach())
        count = (row.clock[..., 6] + 1.5 * outside - 0.5).clamp(0, 1.5 * self.max_outside)
        return count, outside

    def _command(self, row, body, hand):
        cmd = self.command
        episode, common, hold, timer, reward_hold, reached = row.clock[..., :6].unbind(-1)
        angle = quat_error_magnitude(body[..., 3:7], row.goal)
        within = angle < cmd.success_threshold
        # Use the same hard events and exact forward counters as the command.
        # Propagate the derivative of a threshold smoothed by orientation
        # uncertainty, including during the consecutive-step approach.
        gate = torch.sigmoid((cmd.success_threshold - angle) / 0.04)
        indicator = within.float() + (gate - gate.detach())
        hold = torch.where(timer == 0, indicator * (hold + 1), 0)
        success = hold >= cmd.success_hold_steps
        timer = torch.where(success | (timer > 0), timer + 1, 0)
        reward_hold = torch.where((timer > 0) & within, reward_hold + 1, reward_hold)
        switch = timer >= cmd.goal_switch_delay
        goal = mul(row.tag[..., 3:], random_quat_from_uniform(self.rand.uniform_like(row.goal[..., :3])))
        goal = torch.where(switch[..., None], goal, row.goal)
        count, outside = self._cage(row, body, hand)
        bonus = torch.where(within & ~success & ~switch, reward_hold, 0)
        ramp = linear_progress(common + 1, *self.ramp).clamp_min(0.2)
        clock = torch.stack(
            (
                episode + 1,
                common + 1,
                torch.where(success, 0, hold),
                torch.where(switch, 0, timer),
                torch.where(switch | success, 0, reward_hold),
                reached + success,
                count,
                outside,
                bonus,
                ramp,
            ),
            -1,
        )
        return goal, clock, timer

    def _observations(self, row, body, target, goal, clock, timer, hand):
        q, qd = body[..., 13:].chunk(2, -1)
        servo = self.servo
        joint = obs.normalized_joint_pos(q, servo.lower_limits, servo.upper_limits)
        error = joint - obs.normalized_joint_pos(target, servo.lower_limits, servo.upper_limits)
        pos = rotate_inverse(row.tag[..., 3:], body[..., :3] - row.tag[..., :3])
        rot = obs.goal_rot_err_6d_from_quats(body[..., 3:7], goal, row.tag[..., 3:])
        # Native previous_raw_action reads previous(), one slot behind current().
        previous = row.actions[..., :20]
        noisy_pos = obs.cube_pos_in_tag(
            self,
            object_pos=body[..., :3],
            tag_pos=row.tag[..., :3].unsqueeze(1),
            tag_quat=row.tag[..., 3:].unsqueeze(1),
            injection_prob=self.position_injection,
        )
        noisy_rot = obs.goal_rot_err_6d(
            RotationContext({"reorient": Goal(goal)}),
            object_quat=body[..., 3:7],
            tag_quat=row.tag[..., 3:].unsqueeze(1),
            injection_prob=self.rotation_injection,
            noise_std=self.rotation_noise,
        )
        policy = torch.cat(
            (
                joint + (self.rand.uniform_like(joint) * 2 - 1) * self.joint_noise,
                error,
                noisy_pos + (self.rand.uniform_like(pos) * 2 - 1) * self.position_noise,
                previous,
                noisy_rot,
            ),
            -1,
        )
        tips = rotate_vector(row.palm[..., None, 3:].expand(-1, 5, 4), hand[..., 4::4, :]) + row.palm[..., None, :3]
        tips = tips.clone()
        tips[..., 2].sub_(0.5)
        updated = (joint, error, pos, rot, previous, q - servo.default_joint_pos, qd, (tips * 5).flatten(-2))
        history = row.value[..., :HISTORY_SIZE].split(tuple(3 * n for n in HISTORY), -1)
        terms = [torch.cat((old[..., n:], new), -1) for n, old, new in zip(HISTORY, history, updated, strict=True)]
        progress = torch.stack(
            (
                clock[..., 2] / self.command.success_hold_steps,
                timer / self.command.goal_switch_delay,
                clock[..., 0] / self.max_episode,
                clock[..., 5],
                (clock[..., 6] / self.max_outside).clamp_max(1),
            ),
            -1,
        )
        value = torch.cat(
            (*terms, pos, rot, body[..., 7:13], row.value[..., -26:-17], progress, row.value[..., -12:]), -1
        )
        return policy, value

    def advance(self, state, prediction, action, context, *, structured=False, dt=0.02):
        row = Row.read(state)
        body = super().integrate(state, prediction, structured=structured, dt=dt)
        target = self._targets(row, action)
        hand = self.kinematics(body[..., 13:33])
        goal, clock, timer = self._command(row, body, hand)
        policy, value = self._observations(row, body, target, goal, clock, timer, hand)
        return torch.cat(
            (
                body,
                row.palm,
                row.tag,
                goal,
                row.goal,
                action,
                row.actions[..., :40],
                target,
                row.targets[..., :40],
                clock,
                policy,
                value,
            ),
            -1,
        )


@dataclass(frozen=True)
class Goal:
    command: torch.Tensor


@dataclass(frozen=True)
class RotationContext:
    commands: dict[str, Goal]
    rand = RandomSource()


@configclass(kw_only=True)
class CubeCfg(StateTermCfg):
    max_outside: int
    ramp_fractions: tuple[float, float]
    joint_noise: float
    position_noise: float
    position_injection: float
    rotation_injection: float
    rotation_noise: float

    def __call__(self, ctx):
        cmd = ctx.commands["reorient"]
        if cmd.min_goal_steps:
            raise ValueError("Expected native instantaneous switching after the success window")
        servo = ctx.actions["joint_pos"]
        palm = LinkSelector(entity=None, names="right_palm_link")
        tag = SiteSelector(entity=None, names=("right_wrist_tag",))
        joints = JointSelector(entity=None, names=JOINT_NAMES)

        def capture(
            p: torch.Tensor,
            r: torch.Tensor,
            v: torch.Tensor,
            w: torch.Tensor,
            q: torch.Tensor,
            qd: torch.Tensor,
            pp: torch.Tensor,
            pr: torch.Tensor,
            tp: torch.Tensor,
            tr: torch.Tensor,
        ) -> torch.Tensor:
            return torch.cat(
                (
                    p,
                    r,
                    v,
                    w,
                    q,
                    qd,
                    pp,
                    pr,
                    tp[:, 0],
                    tr[:, 0],
                    cmd.command,
                    cmd.command,
                    servo.current(),
                    servo.previous(),
                    servo.history(2),
                    servo.processed_action,
                    p.new_zeros(len(p), 40 + CLOCK_SIZE + 69 + VALUE_SIZE),
                ),
                -1,
            )

        return StateTerm(
            capture,
            CUBE.position,
            CUBE.quaternion,
            CUBE.linear_velocity,
            CUBE.angular_velocity,
            joints.position,
            joints.velocity,
            palm.position,
            palm.quaternion,
            tag.position,
            tag.quaternion,
            representation=CubeState(
                ctx.cfg.sim_substeps,
                servo,
                cmd,
                HandKinematics(cmd.command.device),
                self.max_outside,
                ctx.cfg.max_episode_steps,
                ramp_bounds(ctx.cfg.max_common_steps, *self.ramp_fractions),
                self.joint_noise,
                self.position_noise,
                self.position_injection,
                self.rotation_injection,
                self.rotation_noise,
            ),
        )


@dataclass(frozen=True)
class Feedback(EuclideanState):
    """Auxiliary heads for actuator forces and three contact-dependent labels."""

    @property
    def feature_dim(self):
        return 0

    def features(self, state):
        return state[..., :0]

    def views(self, state):
        return {EFFORT: state[..., :20]}

    def delta(self, state, next_state):
        return next_state

    def integrate(self, state, prediction, *, structured=False, dt=0.02):
        return torch.cat(
            (
                prediction[..., :20],
                prediction[..., 20:21].clamp_min(0),
                prediction[..., 21:22].clamp(0, 1),
                prediction[..., 22:].clamp_min(0),
            ),
            -1,
        )


@configclass
class FeedbackCfg(StateTermCfg):
    def __call__(self, ctx):
        def capture(force: torch.Tensor) -> torch.Tensor:
            return torch.cat((force, torch.zeros_like(force[:, :3])), -1)

        return StateTerm(capture, EFFORT, representation=Feedback(23, error_scale=0.02))


@configclass
class GraspCfg(StateTermCfg):
    def __call__(self, ctx):
        return grasp_term(contact_found(GEOMS))
