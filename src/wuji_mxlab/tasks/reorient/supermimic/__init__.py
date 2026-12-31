"""SuperMimic training on the native Hand2 reorientation task."""

from copy import copy
from dataclasses import dataclass, fields

import torch
from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import ManagerContext
from motrix_rl_supermimic.env import SuperMimicEnv, SuperMimicEnvCfg
from motrix_rl_supermimic.reference_command import ReferenceCommand

from wuji_mxlab.utils.curriculum import linear_progress

from ..mdp.actions import JointPositionOffsetEMAActionCfg
from ..mdp.commands import InHandReorientCommand, InHandReorientCommandCfg
from ..reorient_env_cfg import ReorientEnvCfg, make_reorient_cfg
from .heads import CONTACTS, Imagination, configure_heads
from .state import CubeCfg, FeedbackCfg, GraspCfg, Row

TASK = "wuji-hand2-reorient-supermimic"


@dataclass(frozen=True)
class TimedCommand(InHandReorientCommand, ReferenceCommand):
    def advance(self, ctx: ManagerContext) -> None:
        super().advance(ctx)
        self.frame.add_(1)

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        super().reset(ctx, env_ids, episode_reset)
        self.frame[env_ids] = 0


@configclass(kw_only=True)
class TimedCommandCfg(InHandReorientCommandCfg):
    def __call__(self, ctx):
        source = super().__call__(ctx)
        return TimedCommand(
            frame=torch.zeros_like(source.goal_timer, dtype=torch.long),
            **{f.name: getattr(source, f.name) for f in fields(source) if f.init},
        )


@configclass(kw_only=True)
class ImaginedActionCfg(JointPositionOffsetEMAActionCfg):
    @property
    def simbinding(self):
        return {}

    def action_space(self, *, model):
        return super().action_space(
            model={"ctrl_range": torch.stack((torch.tensor(self.lower_limits), torch.tensor(self.upper_limits)), 1)}
        )


def split_goal(cfg):
    policy = cfg.observations["policy"]
    goal = copy(policy)
    goal.terms = {"goal_rotation": policy.terms.pop("goal_rotation")}
    cfg.observations["goal"] = goal


class CubeResidual(torch.nn.Module):
    """Keep the previous raw action in the interval used by the cube servo."""

    def __init__(self):
        super().__init__()
        self.register_buffer("limit", torch.tensor(1.0, dtype=torch.float32))

    def forward(self, value):
        return self.limit * torch.tanh(value.float() / self.limit)


def _restore_cube_decoder(decoder, state_dict, prefix, *_):
    # Earlier actors have no output transform. Preserve their raw actions
    # both in mxlab play and in the standalone fixed-case evaluator.
    if prefix + "residual.limit" not in state_dict:
        decoder.residual = torch.nn.Identity()
    elif isinstance(decoder.residual, torch.nn.Identity):
        decoder.residual = CubeResidual().to(next(decoder.parameters()).device)


@configclass
class CubeSuperMimicCfg(ReorientEnvCfg, SuperMimicEnvCfg):
    def build_policy(self, agent, policy, goal_dim, action_dim, amp_dtype):
        actor = super().build_policy(agent, policy, goal_dim, action_dim, amp_dtype)
        actor.dec.add_module("residual", CubeResidual())
        actor.dec.register_load_state_dict_pre_hook(_restore_cube_decoder)
        return actor

    def for_evaluation(self):
        cfg = super().for_evaluation()
        split_goal(cfg)
        return cfg

    def for_collection(self):
        # Preserve the privileged term histories for starting an imagined rollout.
        return copy(self)

    def for_imagined(self):
        cfg = copy(self)
        cfg.shared = {}
        cfg.actions = {
            "joint_pos": ImaginedActionCfg(
                **vars(self.actions["joint_pos"]),
            )
        }
        cfg.actions["joint_pos"].encoder_bias_range = (0.0, 0.0)
        configure_heads(cfg)
        return cfg


@registry.envcfg(TASK)
def make_cube_supermimic_cfg() -> CubeSuperMimicCfg:
    cfg = CubeSuperMimicCfg(**vars(make_reorient_cfg()), reference_command="reorient", goal_frames=1)
    cfg.commands["reorient"] = TimedCommandCfg(**vars(cfg.commands["reorient"]))
    policy = cfg.observations["policy"].terms
    position = policy["object_position"]
    rotation = policy["goal_rotation"]
    cfg.world_model_state = {
        "cube": CubeCfg(
            max_outside=cfg.shared["cage"].max_outside_steps,
            ramp_fractions=cfg.rewards["target_rate"].ramp_fractions,
            joint_noise=policy["joint_position"].noise.amplitude,
            position_noise=position.noise.amplitude,
            position_injection=position.params["injection_prob"],
            rotation_injection=rotation.params["injection_prob"],
            rotation_noise=rotation.params["noise_std"],
        ),
        "feedback": FeedbackCfg(),
        "grasp": GraspCfg(),
    }
    split_goal(cfg)
    cfg.imagination = Imagination()
    return cfg


@registry.env(TASK)
class CubeSuperMimicEnv(SuperMimicEnv):
    def _row(self, out):
        return Row.read(out[:, self.world_state.slices["cube"]])

    def _record_clock(self, row, offset):
        cmd = self._reference_command
        cage = self._shared["cage"]
        ramp = self._reward_manager.terms["target_rate"].dispatch.ramp_steps
        common = (self.common_steps + offset).expand_as(cmd.frame)
        row.clock.copy_(
            torch.stack(
                (
                    self._recorder.episode_step + offset,
                    common,
                    cmd.hold_counter,
                    cmd.window_timer,
                    cmd.reward_hold_counter,
                    cmd.goal_reach_count,
                    cage.counter,
                    cage.outside,
                    cmd.reward_hold_counter_snapshot * (cmd.within_threshold & cmd.in_success_window),
                    linear_progress(common, *ramp).clamp_min(0.2),
                ),
                -1,
            )
        )
        row.goal.copy_(cmd.command)

    def _record_obs(self, row, state):
        row.policy.copy_(torch.cat((state.obs["policy"], state.obs["goal"]), 1))
        row.value.copy_(state.obs["value"])

    def _pre_action(self, actions, state):
        super()._pre_action(actions, state)
        row = self._row(self._recorder.s)
        self._record_obs(row, state)
        self._record_clock(row, 0)
        row.targets[:, 20:40].copy_(self._reward_manager.terms["action_hf"].dispatch.history[1])

    def compute_transition(self, state):
        super().compute_transition(state)
        row = self._row(self._recorder.s1)
        row.targets[:, 20:].copy_(self._row(self._recorder.s).targets[:, :40])
        self._record_clock(row, 1)
        # Use the original Manager's contact queries and grouping as supervision.
        feedback = self._recorder.s1[:, self.world_state.slices["feedback"]]
        for i, name in enumerate(CONTACTS):
            feedback[:, 20 + i].copy_(
                self._reward_manager.reward_terms[name] / (self.cfg.rewards[name].weight * self.cfg.ctrl_dt)
            )

    def compute_observation(self, state):
        super().compute_observation(state)
        if hasattr(self, "_recorder"):
            row = self._row(self._recorder.s1)
            self._record_obs(row, state)
            # Done observations belong to the reset episode. Only the pre-reset
            # physical state and reward labels are meaningful on terminal rows.
            done = (state.terminated | state.truncated)[:, None]
            row.policy.masked_fill_(done, 0)
            row.value.masked_fill_(done, 0)
