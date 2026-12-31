"""SuperMimic binding for the native Hand2 multi-axis task."""

from copy import copy
from dataclasses import replace

import torch
from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_rl_supermimic.env import SuperMimicEnv, SuperMimicEnvCfg

from ..mdp.actions import SingleHandResidualEMAActionCfg
from ..mdp.observations import ObjectPoseCamera
from ..motion import axis_points
from ..pen_spin_env_cfg import PEN_TASK, PenEnvCfg, make_pen_cfg
from .conditioning import PhysicsCfg, PulseCfg, record_pulses
from .heads import Imagination, configure_heads
from .reference import TimedMotionCfg
from .states import DOF, PHYSICAL, ContactCfg, ControlCfg, GraspCfg, LoadCfg, PenStateCfg

TASK = PEN_TASK + "-supermimic"


@configclass(kw_only=True)
class ImaginedActionCfg(SingleHandResidualEMAActionCfg):
    def __call__(self, ctx, *, model):
        # Only the action layout is built in imagination. The encoder offset
        # for each sampled environment comes from its replay state.
        return super().__call__(replace(ctx, shared={"encoder_bias": torch.zeros(ctx.num_envs, DOF)}), model=model)


@configclass
class PenSuperMimicCfg(PenEnvCfg, SuperMimicEnvCfg):
    # Only playback can accept a legacy actor. Resuming its optimizer with
    # different observation semantics would silently invalidate the run.
    playback_ema_feedback: bool | None = None

    def build_policy(self, agent, policy, goal_dim, action_dim, amp_dtype):
        actor = super().build_policy(agent, policy, goal_dim, action_dim, amp_dtype)
        if self.playback_ema_feedback is not None:
            actor.register_buffer("ema_residual_feedback", torch.tensor(False))
            actor.register_load_state_dict_pre_hook(self._load_feedback)
        return actor

    def _load_feedback(self, actor, state_dict, prefix, *_):
        key = prefix + "ema_residual_feedback"
        state_dict.setdefault(key, torch.zeros_like(actor.ema_residual_feedback))
        self.playback_ema_feedback = bool(state_dict[key])

    def for_evaluation(self):
        # Play omits both pulse events and startup randomization. The actor
        # does not use the training-only replay context.
        cfg = super().for_evaluation()
        cfg.world_model_context = {}
        cfg.playback_ema_feedback = False
        return cfg

    def for_collection(self):
        # The camera's history belongs to one term, not a stack of policy frames.
        cfg = copy(self)
        cfg.observations = {name: self.observations[name] for name in ("policy", "goal")}
        return cfg

    def for_imagined(self):
        cfg = copy(self)
        cfg.shared = {}
        cfg.actions = {"joint_pos": ImaginedActionCfg(**vars(self.actions["joint_pos"]))}
        configure_heads(cfg)
        return cfg


@registry.envcfg(TASK)
def make_supermimic_cfg() -> PenSuperMimicCfg:
    cfg = PenSuperMimicCfg(**vars(make_pen_cfg()), reference_command="motion", goal_frames=1)
    cfg.commands["motion"] = TimedMotionCfg(**vars(cfg.commands["motion"]))
    policy = cfg.observations["policy"].terms
    cfg.observations["goal"] = {"motion": policy.pop("motion")}
    cfg.rewards["action_rate"] = replace(cfg.rewards["action_rate"], weight=-0.5)
    cfg.observations["value"].terms.pop("motion")
    current = cfg.rewards["overcurrent"]
    cfg.world_model_state = {
        "pen": PenStateCfg(
            camera=policy["object_pose"],
            position_noise=policy["joint_pos"].noise.amplitude,
            velocity_noise=policy["joint_vel"].noise.amplitude,
            velocity_scale=policy["joint_vel"].scale,
        ),
        "control": ControlCfg(),
        "load": LoadCfg(charge_s=current.charge_s, leak_s=current.leak_s),
        "contact": ContactCfg(),
        "grasp": GraspCfg(),
    }
    # Only the physical parameters enter directly. The context probe reads
    # the pulse timing and presents the active wrenches to the world model.
    cfg.world_model_context = {"pulses": PulseCfg(), "physics": PhysicsCfg()}
    cfg.imagination = Imagination()
    return cfg


@registry.env(TASK)
class PenSuperMimicEnv(SuperMimicEnv):
    """Capture Manager-owned memory at its native point in the step lifecycle."""

    def _record_sensors(self, out, state):
        camera = self._observation_terms["policy"]["object_pose"].dispatch
        pen = out[:, self.world_state.slices["pen"]]
        pen[:, PHYSICAL : PHYSICAL + 58].copy_(state.obs["policy"][:, :58])
        if isinstance(camera, ObjectPoseCamera):
            pending = axis_points(camera.history[:, 0], camera.radius, bounded_scale_m=camera.bounded_scale_m)
            pen[:, PHYSICAL + 58 :].copy_(
                torch.cat(
                    (
                        self.action_terms["joint_pos"].encoder_bias,
                        camera.bias_pos,
                        camera.bias_quat,
                        camera.hold_ticks[:, None],
                        pending.flatten(1),
                    ),
                    1,
                )
            )

    def _record_charge(self, out):
        load = out[:, self.world_state.slices["load"]]
        load[:, DOF : 2 * DOF].copy_(self._reward_manager.terms["overcurrent"].dispatch.charge)

    def _pre_action(self, actions, state):
        super()._pre_action(actions, state)
        self._record_sensors(self._recorder.s, state)
        self._record_charge(self._recorder.s)

    def _post_action(self, actions, state):
        super()._post_action(actions, state)
        pulses = self.world_context.slices.get("pulses")
        if pulses is not None:
            record_pulses(self._event_manager, self._recorder.context[:, pulses])

    def compute_transition(self, state):
        super().compute_transition(state)
        self._record_charge(self._recorder.s1)
        self._recorder.s1[:, self.world_state.slices["control"]][:, -1].copy_(self._reference_command.frame)

    def compute_observation(self, state):
        super().compute_observation(state)
        # mxlab play loads the actor after the initial reset, when both signals are zero.
        if self.cfg.playback_ema_feedback:
            state.obs["policy"][:, -DOF:].copy_(self.action_terms["joint_pos"].processed_action)
        if hasattr(self, "_recorder"):
            self._record_sensors(self._recorder.s1, state)
            # The camera has already reset on done lanes. Terminal targets
            # train dynamics only and must not contain the next episode's data.
            pen = self._recorder.s1[:, self.world_state.slices["pen"]]
            pen[:, PHYSICAL:].masked_fill_((state.terminated | state.truncated)[:, None], 0)
