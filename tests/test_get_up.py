"""Getting up from the floor: the flexible robot, the lying start and its rewards."""
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from bipedal_rl.envs import BipedEnv
from bipedal_rl.envs.biped_env import load_ways
from bipedal_rl.envs.terminations import fall_reason
from bipedal_rl.evaluation.mirror import mirror_observations
from bipedal_rl.robot import Biped, load_config
from bipedal_rl.training.train import with_action_scale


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


@pytest.mark.parametrize("level", range(8))
def test_no_level_starts_with_parts_inside_each_other(level):
    env = BipedEnv("get_up", robot_config=load_config(flexible=True))
    env.set_level(env.cfg["curriculum"]["levels"][level])
    for seed in range(60):
        env.reset(seed=seed)
        env.robot.step(1)
        # An impact may press parts together for a moment, but nothing starts inside another.
        assert env.robot.data.contact.dist.min(initial=0) > -0.012
        assert np.abs(env.robot.data.qvel[:3]).max() < 3


def test_starts_on_a_way_up_go_from_standing_back_to_lying():
    ways = load_ways("get_up_ways.npz")
    assert ways["way"].max() + 1 >= 5
    env = BipedEnv("get_up", robot_config=load_config(flexible=True))
    for way in range(ways["way"].max() + 1):
        q, v = ways["qpos"][ways["way"] == way], ways["qvel"][ways["way"] == way]
        env.reset(seed=0)
        env.robot.set_state(q[-1], v[-1])
        assert env.robot.tilt < np.radians(25) and env.robot.torso_height > 0.8 * env.robot.nominal_height
        env.robot.set_state(q[0], v[0])
        assert fall_reason(env.robot) is not None


def test_the_mirrored_start_is_the_mirror_image(monkeypatch):
    env = BipedEnv("get_up", robot_config=load_config(flexible=True))
    level = env.cfg["curriculum"]["levels"][5]
    env.set_level(level | {"reset_noise": {k: 0.0 for k in level["reset_noise"]}})

    class Fixed:                                     # the same moment, with and without the mirror
        def __init__(self, mirrored): self.mirrored = mirrored
        def choice(self, options): return 0 if isinstance(options, np.integer) else options[len(options) // 3]
        def random(self): return 0.0 if self.mirrored else 1.0
        def uniform(self, low, high, size): return np.zeros(size)
    seen = []
    for mirrored in (False, True):
        env.reset(seed=0)
        env._np_random = Fixed(mirrored)
        env._start_on_a_way_up()
        env._action[:] = 0
        env._contact = env._foot_contact()
        seen.append(np.append(env._observe(), [0, 1]))
    np.testing.assert_allclose(mirror_observations(seen[0][None])[0], seen[1], atol=2e-3)


def test_a_policy_keeps_its_behaviour_with_another_action_scale():
    model = PPO("MlpPolicy", BipedEnv("balance"), n_steps=8, batch_size=8, use_sde=True, device="cpu", seed=0)
    old = {k: v.clone() for k, v in model.policy.state_dict().items()}
    ratio = np.array([0.5 / 1.9, 0.5 / 2.1, 0.5 / 1.6] * 2)
    obs = np.random.default_rng(0).normal(size=(20, 30)).astype(np.float32)

    def outputs(obs):
        x = torch.as_tensor(obs)
        d = model.policy.get_distribution(x).distribution
        return d.mean.detach().numpy(), d.stddev.detach().numpy(), model.policy.predict_values(x).detach().numpy()

    mean, std, value = outputs(obs)
    model.policy.load_state_dict(with_action_scale(old, ratio))
    same = obs.copy()
    same[:, 22:28] *= ratio                      # its last action, in the new units
    new_mean, new_std, new_value = outputs(same)
    np.testing.assert_allclose(new_mean, mean * ratio, rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(new_std, std * ratio, rtol=1e-2)
    np.testing.assert_allclose(new_value, value, rtol=1e-3, atol=1e-5)


def test_the_planar_robot_is_refused():
    with pytest.raises(ValueError):
        BipedEnv("get_up", planar=True)


def test_the_other_stages_do_not_start_lying():
    for stage in ("balance", "first_steps"):
        _, info = BipedEnv(stage).reset(seed=0)
        assert info["lying"] is None
