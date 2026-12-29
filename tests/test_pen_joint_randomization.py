"""Joint DR preserves world-fixed samples and physical effort accounting."""

from types import SimpleNamespace

import pytest
import torch
from motrix_env_core.manager.context import BuildContext

from wuji_mxlab.assets.robots.wuji_hand2.wuji_hand2_cfg import JOINT_NAMES
from wuji_mxlab.tasks.pen_spin.mdp.randomization import write_joint_parameters
from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import make_pen_cfg


def test_fixed_samples_reproducible_compact_and_disable_to_nominal() -> None:
    build = BuildContext(cfg=None, actions={}, commands={}, num_envs=5, seed=19)
    task = make_pen_cfg()
    cfg = task.shared["pen_physics"]
    one, two = cfg(build), cfg(build)
    torch.testing.assert_close(one.armature_scale, two.armature_scale)
    torch.testing.assert_close(one.effort_scale, two.effort_scale)
    assert 0.5 <= one.armature_scale.min() < one.armature_scale.max() <= 2
    assert 0.7 <= one.effort_scale.min() < one.effort_scale.max() <= 1.0
    assert cfg.effort_uniform_scale == (0.7, 1.0)
    ids = torch.tensor([4, 1])
    size = len(JOINT_NAMES)
    nominal_effort = torch.tensor([-2.0, 2.0]).expand(size, -1)
    ctx = SimpleNamespace(shared={"pen_physics": one})
    outputs = {"armature": torch.empty(2, size), "effort": torch.empty(2, size, 2)}
    write_joint_parameters(
        ctx,
        ids,
        nominal_armature=torch.ones(size),
        nominal_effort=nominal_effort,
        writes=outputs,
    )
    torch.testing.assert_close(outputs["armature"], one.armature_scale[ids])
    torch.testing.assert_close(outputs["effort"], nominal_effort * one.effort_scale[ids, :, None])
    off = task.for_play().shared["pen_physics"](build)
    for scale in (off.armature_scale, off.effort_scale):
        torch.testing.assert_close(scale, torch.ones(5, size))


@pytest.mark.integration
def test_backend_joint_dr_is_fixed_and_play_nominal() -> None:
    from motrix_env_core.manager.env import ManagerEnv
    from motrix_env_core.sim.model import JointArmatureQuery as NominalArmature
    from motrix_env_core.sim.read import ActuatorForceRangeQuery, JointArmatureQuery, JointFrictionLossQuery
    from motrix_env_core.sim.selection.actuator import ActuatorSelector
    from motrix_env_core.sim.selection.joint import JointSelector
    from motrix_env_core.sim.write import JointArmatureWrite

    from wuji_mxlab.tasks.pen_spin.sensors import ACTUATOR_NAMES

    joints = JointSelector(entity=None, names=JOINT_NAMES)
    actuators = ActuatorSelector(entity=None, names=ACTUATOR_NAMES)
    cfg = make_pen_cfg()
    env = ManagerEnv(cfg, num_envs=4, seed=19)
    env.reset()
    reads = env.sim.compile_reads(
        {
            "armature": JointArmatureQuery(selection=joints),
            "friction": JointFrictionLossQuery(selection=joints),
            "damping": joints.damping,
            "effort": ActuatorForceRangeQuery(selection=actuators),
        }
    )
    reads.execute()
    before = {key: reads.view(key).clone() for key in reads.keys}
    assert not before["friction"].any()
    assert not before["damping"].any()
    force_query = actuators.default_force_range
    nominal_force = force_query.resolve(env.sim.compile_model((force_query,)), context="nominal effort")
    torch.testing.assert_close(
        before["effort"], nominal_force * env._manager_context.shared["pen_physics"].effort_scale[..., None]
    )
    torch.testing.assert_close(
        before["armature"],
        env._manager_context.shared["pen_physics"].armature_scale
        * torch.tensor(
            [0.00024776948539584, 0.00020720700139968, 0.00012912503586048, 7.739132190912e-05]
            + [0.00024776948539584, 3.904132489344e-05, 3.904132489344e-05, 3.904132489344e-05] * 3
            + [9.943990816896e-05, 2.697100022592e-05, 2.697100022592e-05, 2.697100022592e-05]
        ),
        atol=1e-10,
        rtol=1e-5,
    )
    assert not torch.equal(before["armature"][0], before["armature"][1])
    env.step(torch.zeros(4, 20))
    # A reset must not reapply startup samples over an effective parameter change.
    override = env.sim.compile_writes({"armature": JointArmatureWrite(selection=joints)})
    before["armature"][1] *= 1.5
    override.buffer("armature").copy_(before["armature"])
    override.execute()
    env.reset(torch.tensor([3, 1]))
    reads.execute()
    for key, value in before.items():
        torch.testing.assert_close(reads.view(key), value)
    play = ManagerEnv(make_pen_cfg().for_play(), num_envs=2, seed=19)
    play.reset()
    query = NominalArmature(joints)
    nominal = query.resolve(play.sim.compile_model((query,)), context="nominal armature")
    play_reads = play.sim.compile_reads(
        {"armature": JointArmatureQuery(selection=joints), "effort": ActuatorForceRangeQuery(selection=actuators)}
    )
    play_reads.execute()
    torch.testing.assert_close(play_reads.view("armature"), nominal.expand(2, -1))
    torch.testing.assert_close(play_reads.view("effort"), nominal_force.expand(2, -1, -1))


def test_effort_randomization_cannot_exceed_firmware() -> None:
    physics = make_pen_cfg().shared["pen_physics"]
    physics.effort_uniform_scale = (0.7, 1.05)
    with pytest.raises(ValueError, match="firmware limit"):
        physics(BuildContext(cfg=None, actions={}, commands={}, num_envs=2, seed=0))
