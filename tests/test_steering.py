"""Walking to a point: what the policy is told, how it is rewarded, how it starts."""
import math

import numpy as np
import pytest

from bipedal_rl import runs
from bipedal_rl.envs import BipedEnv
from bipedal_rl.evaluation.evaluate import policy_controller, zero_controller
from bipedal_rl.evaluation.point_test import point_test, random_points
from bipedal_rl.training.train import load_ppo_config, train

TINY = dict(steps_per_env=128, minibatch=128, epochs=1, eval_every=512, eval_episodes=2,
            checkpoint_every=512, hidden_layers=[16, 16])


def turn_robot(env, yaw):
    env.robot.data.qpos[3:7] = math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)
    env.robot.step(1)


def test_the_policy_is_told_the_direction_relative_to_itself():
    env = BipedEnv("steer")
    obs, _ = env.reset(seed=0, options={"command": 0.1, "target": (0.0, 1.0)})
    assert obs.shape == (32,)
    assert obs[30:] == pytest.approx([1, 0], abs=0.1)          # to its left
    turn_robot(env, math.pi / 2)                               # now facing it
    assert env._observe()[30:] == pytest.approx([0, 1], abs=0.1)
    turn_robot(env, math.pi)                                   # now to its right
    assert env._observe()[30:] == pytest.approx([-1, 0], abs=0.1)


def test_standing_robots_get_no_direction():
    obs, _ = BipedEnv("steer").reset(seed=0, options={"command": 0.0})
    assert obs[30:].tolist() == [0, 1]


def test_random_points_respect_the_level():
    env = BipedEnv("steer")
    env.set_level({"target": {"angle": 30.0}})
    for seed in range(30):
        env.reset(seed=seed)
        distance = np.hypot(*(env.target - env.robot.torso_pos[:2]))
        assert 0.5 <= distance <= 1.0 and abs(env.direction_error) <= math.radians(30) + 1e-9


def test_turning_towards_the_point_pays_and_away_costs():
    env = BipedEnv("steer")
    paid = []
    for yaw in (0.2, -0.2):
        env.reset(seed=0, options={"command": 0.1, "target": (0.0, 1.0)})
        turn_robot(env, yaw)
        terms = env.step(np.zeros(6))[4]["reward_terms"]
        paid.append((terms["heading_drift"], terms["facing"]))
    assert paid[0][0] > 0 > paid[1][0] and paid[0][1] > paid[1][1]


def test_reaching_a_random_point_pays_once_and_gives_a_new_one():
    env = BipedEnv("steer")
    env.reset(seed=0)
    env.target = env.robot.torso_pos[:2] + [0.05, 0]
    env._deviation = env._direction_deviation()
    _, _, _, _, info = env.step(np.zeros(6))
    assert info["reached"] == 1 and info["reward_terms"]["reached"] == 5.0
    assert abs(info["reward_terms"]["heading_drift"]) < 0.5    # no jump from the new point
    _, _, _, _, info = env.step(np.zeros(6))
    assert info["reached"] == 1 and info["reward_terms"]["reached"] == 0
    assert abs(info["reward_terms"]["heading_drift"]) < 0.5


def test_a_chosen_point_ends_in_standing():
    env = BipedEnv("steer")
    env.reset(seed=0, options={"command": 0.0})
    env.go_to((0.05, 0.0), 0.1)
    assert env.command == 0.1
    obs, *_, info = env.step(np.zeros(6))
    assert info["reached"] == 1 and env.command == 0 and env.target is None
    assert obs[30:].tolist() == [0, 1]


def test_other_stages_are_unchanged():
    env = BipedEnv("first_steps")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (30,) and env.target is None
    terms = env.step(np.zeros(6))[4]["reward_terms"]
    assert terms["facing"] == terms["reached"] == 0


def test_new_inputs_start_without_effect(tmp_path, monkeypatch):
    from stable_baselines3 import PPO

    monkeypatch.setattr(runs, "ROOT", tmp_path)
    old = runs.create_run(tmp_path / "old", "first_steps", load_ppo_config(**TINY), seed=0)
    train(tmp_path / "old", old, 512)
    path = runs.find_checkpoint(tmp_path / "old")
    new = runs.create_run(tmp_path / "new", "steer", load_ppo_config(**TINY), seed=0)
    new["init"] = {"checkpoint": str(path.relative_to(tmp_path)), "sha256": runs.file_hash(path)}
    train(tmp_path / "new", new, 512)
    before = PPO.load(path, device="cpu")
    start = PPO.load(runs.find_checkpoint(tmp_path / "new", "untrained"), device="cpu")
    after = PPO.load(runs.find_checkpoint(tmp_path / "new"), device="cpu")
    obs = np.random.default_rng(0).normal(size=(20, 32)).astype(np.float32)
    act = lambda m, o: policy_controller(m)(o, 6)
    np.testing.assert_allclose(act(start, obs), act(before, obs[:, :30]), atol=1e-6)
    other = obs.copy()
    other[:, 30:] = 0, 1
    np.testing.assert_array_equal(act(start, obs), act(start, other))
    assert not np.array_equal(act(after, obs), act(after, other))      # it learns to use them


def test_point_test_covers_all_directions_and_standing_still_fails():
    angles = np.degrees([a for _, a in random_points(200)])
    assert np.histogram(angles, bins=8, range=(-180, 180))[0].tolist() == [25] * 8
    env = BipedEnv("steer")
    results = point_test({"env": env.cfg, "robot": env.robot.cfg}, zero_controller, 4, seconds=2.0)
    assert not any(r["success"] for r in results) and all(r["survived"] for r in results)
