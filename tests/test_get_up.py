"""Getting up from the floor: the flexible robot, the lying start and its rewards."""
import numpy as np
import pytest

from bipedal_rl.envs import BipedEnv
from bipedal_rl.envs.terminations import fall_reason
from bipedal_rl.robot import Biped, load_config


@pytest.fixture(scope="module")
def env():
    return BipedEnv("get_up", robot_config=load_config(flexible=True))


def test_the_flexible_robot_only_bends_further():
    usual, flexible = Biped(load_config()), Biped(load_config(flexible=True))
    assert (flexible.joint_low <= usual.joint_low).all() and (flexible.joint_high > usual.joint_high).all()
    assert flexible.total_mass == usual.total_mass and flexible.nominal_height == usual.nominal_height
    np.testing.assert_array_equal(flexible.model.actuator_forcerange, usual.model.actuator_forcerange)
    assert usual.model.npair == 0 and flexible.model.npair == 10


def test_folded_legs_are_stopped_by_the_body():
    robot = Biped(load_config(flexible=True))
    robot.model.opt.gravity[:] = 0
    robot.reset(lift=0.5)
    robot.set_targets(np.tile(np.radians([90, 150, 75]), 2))
    for _ in range(50):
        robot.step()
    assert robot.data.ncon > 0
    assert robot.data.contact.dist.min() > -0.004


def test_it_starts_lying_and_the_episode_goes_on(env):
    lying, speeds = set(), []
    for seed in range(40):
        _, info = env.reset(seed=seed)
        assert fall_reason(env.robot) is not None
        speeds.append(np.abs(env.robot.data.qvel).max())
        lying.add(info["lying"])
    assert np.median(speeds) < 0.5                              # most have settled; some still roll
    assert {"back", "front", "left", "right"} <= lying
    for i in range(env.max_steps):
        _, _, terminated, truncated, info = env.step(np.zeros(6))
        assert not terminated
    assert truncated and info["up_time"] == 0


def test_the_same_seed_gives_the_same_start(env):
    a, _ = env.reset(seed=5)
    b, _ = env.reset(seed=5)
    np.testing.assert_array_equal(a, b)


def test_standing_pays_far_more_than_lying(env):
    def per_second():
        total = 0
        for _ in range(100):
            _, reward, _, _, info = env.step(np.zeros(6))
            total += reward
        return total / 2, info
    env.reset(seed=1)
    lying, info = per_second()
    assert info["up_time"] == 0
    env.reset(seed=1)
    env.robot.reset()                                            # upright instead
    standing, info = per_second()
    assert info["up_time"] == pytest.approx(2.0, abs=0.1)
    assert standing > 6 and lying < 2.5


def test_actions_reach_every_joint_limit(env):
    robot = env.robot
    assert (robot.nominal + env._action_scale >= robot.joint_high - 1e-9).all()
    assert (robot.nominal - env._action_scale <= robot.joint_low + 1e-9).all()


def test_the_planar_robot_is_refused():
    with pytest.raises(ValueError):
        BipedEnv("get_up", planar=True)


def test_the_other_stages_do_not_start_lying():
    for stage in ("balance", "first_steps"):
        _, info = BipedEnv(stage).reset(seed=0)
        assert info["lying"] is None
