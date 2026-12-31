"""Reconstruct native cube observations and reward components for SuperMimic."""

from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.manager.terminations import FuncTerminationCfg
from motrix_rl_supermimic.imagination import ImaginationCfg, ImaginationTerm, ReferenceView

from ...supermimic.contacts import GRASP_WIDTH, grasp_features
from .state import CubeState, Row

CONTACTS = ("tip_slide", "palm_detach", "finger_collision")


@dataclass(frozen=True)
class View(ReferenceView):
    row: Row
    feedback: torch.Tensor


@dataclass(kw_only=True)
class CubeImagination(ImaginationTerm):
    max_episode: int

    def initial_state(self, frame):
        state = torch.zeros(len(frame), CubeState.size + 23 + GRASP_WIDTH, device=frame.device)
        row = Row.read(state[:, : CubeState.size])
        for pose in (row.body, row.palm, row.tag):
            pose[:, 6] = 1
        row.goal[:, 3] = 1
        row.reward_goal[:, 3] = 1
        return state

    def goals(self, frame):
        raise RuntimeError("Cube goals depend on the predicted object orientation")

    def reference_view(self, frame, context, state, derived):
        row = Row.read(state["cube"])
        return View(frame, context, row.reward_goal, row, state["feedback"])

    def valid_starts(self, frame, horizon):
        return frame + horizon < self.max_episode


@configclass
class Imagination(ImaginationCfg):
    def __call__(self, ctx):
        return CubeImagination(
            max_episode=ctx.cfg.max_episode_steps, state_dependent_goal=True, dynamics_probes=(grasp_features,)
        )


def policy(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["reorient"].row.policy[:, :63]


def goal(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["reorient"].row.policy[:, 63:]


def value(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["reorient"].row.value


def failure(ctx: ManagerContext, limit) -> torch.Tensor:
    return torch.sigmoid((ctx.commands["reorient"].row.clock[:, 6] - limit) * 2.0)


def pose(ctx: ManagerContext, default) -> torch.Tensor:
    return (ctx.commands["reorient"].row.body[:, 13:33] - default).square().sum(1)


def cage(ctx: ManagerContext, limit) -> torch.Tensor:
    clock = ctx.commands["reorient"].row.clock
    return clock[:, 7] * clock[:, 6] / limit * 4.0


def hold(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["reorient"].row.clock[:, 8]


def difference(ctx: ManagerContext, order) -> torch.Tensor:
    row = ctx.commands["reorient"].row
    a, b, c = row.targets.chunk(3, -1)
    change = a - b if order == 1 else a - 2 * b + c
    return torch.where(row.clock[:, 0] > order, change.square().sum(-1) * row.clock[:, 9], 0.0)


def rate(ctx: ManagerContext) -> torch.Tensor:
    a, b, c = ctx.commands["reorient"].row.actions.chunk(3, -1)
    return (a - b).square().sum(1) + (a - 2 * b + c).square().sum(1)


def contact(ctx: ManagerContext, index) -> torch.Tensor:
    return ctx.commands["reorient"].feedback[:, 20 + index]


def configure_heads(cfg):
    cfg.observations = {
        key: {"input": FuncObservationCfg(func=func)}
        for key, func in (("policy", policy), ("goal", goal), ("value", value))
    }
    limit = cfg.world_model_state["cube"].max_outside
    cfg.soft_termination = FuncTerminationCfg(func=failure, params={"limit": limit})
    terms = cfg.rewards

    def term(name, func, **kwargs):
        return FuncRewardCfg(func=func, params=kwargs, weight=terms[name].weight)

    cfg.rewards = {
        "cage_escape": term("cage_escape", cage, limit=limit),
        "orientation": terms["orientation"],
        "hand_pose": term("hand_pose", pose, default=torch.tensor(cfg.actions["joint_pos"].default_joint_pos)),
        "torque": terms["torque"],
        "action_rate": term("action_rate", rate),
        "action_hf": term("action_hf", difference, order=terms["action_hf"].order),
        "target_rate": term("target_rate", difference, order=terms["target_rate"].order),
        "action_sat_hinge": terms["action_sat_hinge"],
        "hold": term("hold", hold),
        **{k: term(k, contact, index=i) for i, k in enumerate(CONTACTS)},
    }
    if terms.keys() != cfg.rewards.keys():
        raise ValueError("Missing cube reward in imagination")
