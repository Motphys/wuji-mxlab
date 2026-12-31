"""Run the pen terms on imagined states without a simulator or mutable managers."""

import math
from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.manager.terminations import FuncTerminationCfg
from motrix_env_core.math.rotation import quat_to_mat
from motrix_rl_supermimic.imagination import ContextProbe, ImaginationCfg, ImaginationTerm, ReferenceView
from motrix_rl_supermimic.world_state import WorldState

from ...supermimic.contacts import grasp_features
from ..motion import axis_points
from .conditioning import ActiveWrenches
from .reference import Timeline
from .states import CONTROL, DOF, PHYSICAL, SENSOR


@dataclass(frozen=True)
class View(ReferenceView):
    state: WorldState
    object_pose: torch.Tensor
    object_axis_points: torch.Tensor
    joint_pos: torch.Tensor
    link_pos: torch.Tensor


@dataclass(kw_only=True)
class PenImagination(ImaginationTerm):
    timeline: Timeline
    width: int

    def initial_state(self, frame):
        state = torch.zeros(len(frame), self.width, device=frame.device)
        state[:, :7] = self.timeline.pose[frame]
        state[:, 13:33] = self.goals(frame)[:, :20]
        state[:, PHYSICAL + SENSOR + CONTROL - 1] = frame
        return state

    def valid_starts(self, frame, horizon):
        return frame + horizon <= self.timeline.ends[frame]

    def goals(self, frame):
        return self.timeline.goals[frame]

    def reference_view(self, frame, context, state, derived):
        # Native reward is computed before command.advance(). Observations use
        # the new command, including at the end of a first-frame hold.
        # The last transition has a valid reward at the final clip frame.
        # Its successor clock may equal the next clip's start or the table
        # length. The recorded command stays clamped to this clip's end.
        published = state["control"][..., -1].long()
        target = (frame - 1).maximum(self.timeline.starts[published])
        goal = self.goals(target)
        return View(
            published,
            context,
            self.goals(published),
            state,
            self.timeline.pose[target],
            self.timeline.points[target],
            goal[:, :20],
            goal[:, 26:].reshape(-1, 21, 3),
        )


@configclass
class Imagination(ImaginationCfg):
    def __call__(self, ctx):
        motion = ctx.commands["motion"]
        timeline = Timeline(motion)
        alpha = ctx.actions["joint_pos"].alpha

        states = {name: cfg(ctx).representation for name, cfg in ctx.cfg.world_model_state.items()}
        kinematics = states["pen"].kinematics

        def finger_geometry(state):
            pen = state["pen"]
            axis = quat_to_mat(pen[..., 3:7])[..., None, :, 0]
            centers = kinematics(pen[..., 13 : 13 + DOF], centers=True)
            relative = centers - pen[..., None, :3]
            projection = (relative * axis).sum(-1, keepdim=True)
            normal = relative - projection * axis
            # Geometry only. BCE supervision still comes from actual collisions.
            return torch.cat((normal.flatten(-2), normal.norm(dim=-1), projection.squeeze(-1)), -1)

        def servo_offset(state):
            # Only the world model sees simulator state. The policy still
            # receives exactly the native delayed, noisy measurements.
            pen, control = state["pen"], state["control"]
            frame = control[..., -1].long()
            bias = pen[..., PHYSICAL + 58 : PHYSICAL + 58 + DOF]
            prior = (1 - alpha) * control[..., 3 * DOF : -1]
            # The dynamics network already sees the current raw action.
            # Supply only the action-independent part of the control error.
            return timeline.goals[frame, :DOF] + prior - bias - pen[..., 13 : 13 + DOF]

        probes = (grasp_features, servo_offset, finger_geometry)
        if "pulses" in ctx.cfg.world_model_context:
            probes += (ContextProbe(ActiveWrenches(ctx.cfg.ctrl_dt)),)
        return PenImagination(
            timeline=timeline,
            dynamics_probes=probes,
            width=sum(state.size for state in states.values()),
        )


def policy(ctx: ManagerContext) -> torch.Tensor:
    state = ctx.commands["motion"].state
    return torch.cat((state["pen"][:, PHYSICAL : PHYSICAL + 58], state["control"][:, :DOF]), -1)


def last_action(ctx: ManagerContext) -> torch.Tensor:
    # The critic also runs on the initial replay row.
    return ctx.commands["motion"].state["control"][:, :DOF]


def joint_error(ctx: ManagerContext, *, joint_pos: torch.Tensor) -> torch.Tensor:
    return joint_pos - ctx.commands["motion"].command[:, :DOF]


def link_error(ctx: ManagerContext, *, link_pos: torch.Tensor) -> torch.Tensor:
    return link_pos.flatten(1) - ctx.commands["motion"].command[:, 26:]


def soft_failure(ctx: ManagerContext, position, cosine) -> torch.Tensor:
    ref = ctx.commands["motion"]
    pose = ref.state["pen"][:, :7]
    distance = (pose[:, :3] - ref.object_pose[:, :3]).norm(dim=-1)
    a, b = axis_points(pose).unbind(1)
    u, v = ref.object_axis_points.unbind(1)
    alignment = torch.nn.functional.cosine_similarity(a - b, u - v, dim=-1)
    return 1 - torch.sigmoid((position - distance) / 0.004) * torch.sigmoid((alignment - cosine) / 0.05)


def action_rate(ctx: ManagerContext) -> torch.Tensor:
    a, b, c = ctx.commands["motion"].state["control"][:, :60].chunk(3, -1)
    return ((a - b).square() + (a - 2 * b + c).square()).sum(1)


def collision(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["motion"].state["contact"].sum(1)


def torque(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["motion"].state["load"][:, :20].square().sum(1)


def overcurrent(ctx: ManagerContext, threshold) -> torch.Tensor:
    charge = ctx.commands["motion"].state["load"][:, 20:40]
    return (charge - threshold).clamp_min(0.0).sum(1) / (1 - threshold)


def configure_heads(cfg):
    # Keep the original value terms except the history and reference
    # alignment. The critic needs the published goal, rewards use its predecessor.
    value = cfg.observations["value"].terms.copy()
    value["last_action"] = FuncObservationCfg(func=last_action)
    value["joint_position_error"] = FuncObservationCfg(
        func=joint_error, params={"joint_pos": value["joint_pos"].params["joint_pos"]}
    )
    value["link_position_error"] = FuncObservationCfg(
        func=link_error, params={"link_pos": value["link_pos"].params["link_pos"]}
    )
    cfg.observations = {
        "policy": {"sensors": FuncObservationCfg(func=policy)},
        "goal": cfg.observations["goal"],
        "value": value,
    }
    terms = cfg.rewards
    cfg.rewards = {name: terms[name] for name in ("object_pos", "object_axis", "link_pos", "joint_pos")}
    for name, func in (
        ("action_rate", action_rate),
        ("finger_collision", collision),
        ("torque", torque),
        ("overcurrent", overcurrent),
    ):
        cfg.rewards[name] = FuncRewardCfg(
            func=func,
            weight=terms[name].weight,
            params={"threshold": terms[name].threshold} if name == "overcurrent" else {},
        )
    if cfg.rewards.keys() != terms.keys():
        raise ValueError("Missing pen reward in imagination")
    cfg.soft_termination = FuncTerminationCfg(
        func=soft_failure,
        params={
            "position": cfg.terminations["position"].params["threshold"],
            "cosine": math.cos(cfg.terminations["shaft"].params["threshold"]),
        },
    )
