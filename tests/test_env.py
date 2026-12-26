"""M2: the environment honours the Gymnasium contract and its own documentation."""
import copy
import math
import warnings

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env as gym_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env

from bipedal_rl.envs import BipedEnv
from bipedal_rl.envs.config import load_stage, stage_names
from bipedal_rl.robot import Biped

VARIANTS = {"6joint": {}, "8joint": {"hip_roll": True}, "planar": {"planar": True}}

UPRIGHT_STAGES = [s for s in stage_names() if s != "get_up"]


@pytest.fixture(params=VARIANTS, ids=list(VARIANTS))
def variant(request):
    return VARIANTS[request.param]


def quiet_config(stage="stand", **changes):
    """A stage without reset noise."""
    cfg = copy.deepcopy(load_stage(stage))
    cfg["reset_noise"] = {k: 0.0 for k in cfg["reset_noise"]}
    cfg.update(changes)
    return cfg


def zero(env):
    return np.zeros(env.action_space.shape, np.float32)


# -- spaces and API ----------------------------------------------------------
def test_spaces(variant):
    env = BipedEnv(**variant)
    n = 8 if variant.get("hip_roll") else 6
    assert env.action_space.shape == (n,)
    assert env.observation_space.shape == (12 + 3 * n,)
    assert (env.action_space.low == -1).all() and (env.action_space.high == 1).all()


def test_official_checkers(variant):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # A symmetric Box is what we want; the checker only remarks on infinities.
        gym_check_env(BipedEnv("walk", **variant), skip_render_check=True)
        sb3_check_env(BipedEnv("walk", **variant))


@pytest.mark.parametrize("stage", stage_names())
def test_long_random_run_stays_inside_the_spaces(stage, variant):
    if stage == "get_up" and variant.get("planar"):
        pytest.skip("the planar robot cannot start lying down")
    env = BipedEnv(stage, **variant)
    obs, _ = env.reset(seed=0)
    env.action_space.seed(0)
    falls = 0
    for _ in range(8500):   # x 12 combinations = 102,000 steps
        assert env.observation_space.contains(obs)
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert math.isfinite(reward) and not (terminated and truncated)
        assert info["fall_reason"] != "invalid_state"
        assert terminated == (info["fall_reason"] is not None)
        assert reward == pytest.approx(sum(info["reward_terms"].values()))
        if terminated or truncated:
            falls += terminated
            obs, _ = env.reset()
    assert env.observation_space.contains(obs)
    assert falls == 0 if stage == "get_up" else falls > 10   # there a fall is not the end


def test_actions_outside_the_space_are_clipped():
    a, b = BipedEnv(), BipedEnv()
    a.reset(seed=1), b.reset(seed=1)
    obs_a = a.step(np.full(6, 50.0))[0]
    obs_b = b.step(np.ones(6))[0]
    assert np.array_equal(obs_a, obs_b)


def test_bad_actions_and_missing_reset_raise():
    env = BipedEnv()
    with pytest.raises(RuntimeError):
        env.step(zero(env))
    env.reset(seed=0)
    for bad in (np.full(6, np.nan), np.zeros(5)):
        with pytest.raises(ValueError):
            env.step(bad)


def test_action_maps_to_the_documented_joint_targets(variant):
    env = BipedEnv(**variant)
    env.reset(seed=0)
    action = np.linspace(-0.6, 0.6, env.robot.num_joints)
    env.step(action)
    scale = np.array([0.25 if "roll" in n else 0.5 for n in env.robot.joint_names])
    assert env.robot.data.ctrl == pytest.approx(env.robot.nominal + scale * action)


def test_observation_layout():
    env = BipedEnv(config=quiet_config("walk"))
    obs, _ = env.reset(seed=0, options={"command": 0.2})
    assert obs[0] == pytest.approx(0.8)                       # command * 4
    assert obs[1:4] == pytest.approx([0, 0, -1], abs=1e-6)    # gravity
    assert obs[4:28] == pytest.approx(np.zeros(24), abs=1e-6)
    action = np.array([0.1, -0.2, 0.3, 0.2, -0.1, 0.05])
    for _ in range(3):
        obs = env.step(action)[0]
    robot = env.robot
    linear, angular = robot.torso_velocity
    assert obs[4:7] == pytest.approx(2 * linear, abs=1e-5)
    assert obs[7:10] == pytest.approx(0.25 * angular, abs=1e-5)
    assert obs[10:16] == pytest.approx(robot.joint_pos - robot.nominal, abs=1e-5)
    assert obs[16:22] == pytest.approx(0.1 * robot.joint_vel, abs=1e-5)
    assert obs[22:28] == pytest.approx(action, abs=1e-6)
    assert np.array_equal(obs[28:30], robot.foot_forces() > 0.5)


def test_observation_ignores_position_and_heading():
    env = BipedEnv(config=quiet_config())
    before, _ = env.reset(seed=0)
    d = env.robot.data
    d.qpos[:2] = 5.0, -3.0
    d.qpos[3:7] = math.cos(0.6), 0, 0, math.sin(0.6)
    env.robot.step(1)
    turned = env._observe()
    env.reset(seed=0)
    env.robot.step(1)
    assert turned == pytest.approx(env._observe(), abs=1e-4)


# -- reset -------------------------------------------------------------------
@pytest.mark.parametrize("stage", UPRIGHT_STAGES)
def test_resets_are_varied_and_never_start_fallen(stage, variant):
    env = BipedEnv(stage, **variant)
    env.reset(seed=0)
    starts = []
    for _ in range(200):
        obs, info = env.reset()
        assert env.observation_space.contains(obs)
        assert env.robot.lowest_foot_point() == pytest.approx(0, abs=1e-9)
        assert not env.step(zero(env))[2]
        low, high = env.cfg["command"]["speed"]
        assert info["command"] == 0 or low <= info["command"] <= high
        starts.append(obs)
    assert np.std(starts, axis=0)[10:16].min() > 0.01


def test_reset_leaves_nothing_behind():
    """After a violent, pushed episode, a seeded reset equals a fresh environment."""
    used, fresh = BipedEnv("balance"), BipedEnv("balance")
    rng = np.random.default_rng(0)
    used.reset(seed=5)
    for _ in range(300):
        if used.step(rng.uniform(-1, 1, 6))[2]:
            used.reset()
    used.robot.set_push((9, 9, 0))
    a, b = used.reset(seed=7)[0], fresh.reset(seed=7)[0]
    assert np.array_equal(a, b)
    for _ in range(200):
        action = rng.uniform(-0.3, 0.3, 6)
        ra, rb = used.step(action), fresh.step(action)
        assert np.array_equal(ra[0], rb[0]) and ra[1:4] == rb[1:4]
        if ra[2]:
            break


def test_different_seeds_differ():
    env = BipedEnv()
    assert not np.array_equal(env.reset(seed=1)[0], env.reset(seed=2)[0])


# -- episode end -------------------------------------------------------------
def test_time_limit_truncates_without_a_fall_penalty():
    env = BipedEnv("stand")
    env.reset(seed=0)
    for step in range(1, 501):
        _, _, terminated, truncated, info = env.step(zero(env))
        assert not terminated
        assert truncated == (step == 500)
    assert info["reward_terms"]["fall"] == 0
    with pytest.raises(RuntimeError):
        env.step(zero(env))


def test_fall_terminates_with_the_penalty_paid_once():
    env = BipedEnv("stand")
    env.reset(seed=0)
    env.robot.set_push((15, 0, 0))
    paid = []
    for _ in range(100):
        _, _, terminated, truncated, info = env.step(zero(env))
        paid.append(info["reward_terms"]["fall"])
        if terminated:
            break
    assert terminated and not truncated and info["fall_reason"]
    assert paid[-1] == -2.0 and not any(paid[:-1])


def test_fall_on_the_last_step_counts_as_a_fall():
    env = BipedEnv(config=quiet_config(episode_seconds=0.02))
    env.reset(seed=0)
    env.robot.data.qpos[2] = 0.04
    _, _, terminated, truncated, _ = env.step(zero(env))
    assert terminated and not truncated


def test_diverged_simulation_ends_safely():
    env = BipedEnv()
    env.reset(seed=0)
    env.robot.data.qvel[0] = np.nan
    obs, reward, terminated, _, info = env.step(zero(env))
    assert terminated and info["fall_reason"] == "invalid_state"
    assert env.observation_space.contains(obs) and reward == -2.0
    obs, _ = env.reset()
    assert env.observation_space.contains(obs)
    assert not env.step(zero(env))[2]


# -- measurements behind the reward ------------------------------------------
def test_pushes_happen_only_in_the_balance_stage():
    for stage, expected in (("stand", False), ("balance", True)):
        env = BipedEnv(stage)
        env.reset(seed=0)
        lengths, length, forces = [], 0, []
        for _ in range(400):
            done = env.step(zero(env))[2]
            force = np.linalg.norm(env.robot.data.xfrc_applied[env.robot._torso, :3])
            if force:
                length += 1
                forces.append(force)
            elif length:
                lengths.append(length)
                length = 0
            if done:
                length = 0
                env.reset()
        assert bool(forces) == expected
        if expected:
            assert set(lengths) == {5}   # 0.1 s
            low, high = env.cfg["push"]["force"]
            assert low <= min(forces) and max(forces) <= high


def test_requested_push_happens_once_as_specified():
    env = BipedEnv("balance")
    env.reset(seed=0, options={"push": {"force": (0.5, -1.0), "time": 0.5}})
    forces = []
    for _ in range(499):
        env.step(zero(env))
        forces.append(env.robot.data.xfrc_applied[env.robot._torso, :2].copy())
    pushed = [k for k, f in enumerate(forces) if f.any()]
    assert pushed == [25, 26, 27, 28, 29]
    assert forces[25] == pytest.approx([0.5, -1.0])


def test_velocity_is_measured_along_the_heading():
    env = BipedEnv(config=quiet_config())
    env.reset(seed=0)
    d, half = env.robot.data, math.radians(90) / 2
    d.qpos[2] += 0.5
    d.qpos[3:7] = math.cos(half), 0, 0, math.sin(half)   # face world +y
    d.qvel[:2] = -0.1, 0.4
    env.robot.step(1)
    assert env.robot.heading_velocity == pytest.approx([0.4, 0.1], abs=0.005)


def test_energy_counts_braking_as_effort():
    """Mean power is the average of |torque * speed|, including while braking."""
    robot, reference = Biped(), Biped()
    signed = total = 0.0
    for r in (robot, reference):
        r.reset(lift=1.0)
    for k in range(20):
        for r in (robot, reference):
            r.set_targets(r.nominal + 0.3 * (-1) ** (k // 5))
        works = []
        for _ in range(5):
            mujoco.mj_forward(reference.model, reference.data)
            works.append(reference.torques * reference.joint_vel)
            mujoco.mj_step(reference.model, reference.data)
        robot.step()
        expected = np.abs(works).sum() / 5
        assert robot.mean_power == pytest.approx(expected, rel=0.02, abs=1e-4)
        signed += np.sum(works) / 5
        total += expected
    assert signed < 0.8 * total   # braking really occurred


def test_support_timer_restarts_when_the_contact_pattern_changes(monkeypatch):
    env = BipedEnv(config=quiet_config("walk"))
    env.reset(seed=0, options={"command": 0.2})
    left, right, both = (np.array(c) for c in ((True, False), (False, True), (True, True)))
    flicker = [right] * 2 + [left] * 2   # too short to count as a step with the right foot
    pattern = ([both] + [left] * 20 + [both] * 3 + [left] * 2 + [both] + [right] * 5
               + [left] * 5 + flicker)
    paid = []
    for contact in pattern:
        monkeypatch.setattr(env, "_foot_contact", lambda c=contact: c)
        info = env.step(zero(env))[4]
        paid.append(info["reward_terms"]["single_support"] > 0)
    # Paid at 0.00 ... 0.34 s (18 steps), then only again after using the other foot.
    assert paid == ([False] + [True] * 18 + [False] * 2 + [False] * 3 + [False] * 2 + [False]
                    + [True] * 5 + [True] * 5 + [True] * 2 + [False] * 2)


def test_curriculum_levels_apply_from_the_next_reset_and_keep_the_spaces():
    env = BipedEnv("first_steps")
    levels = env.cfg["curriculum"]["levels"]
    assert env.reset(seed=0)[1]["command"] == pytest.approx(0.10)
    env.set_level(levels[2])
    assert env.cfg["push"]["force"] == [0, 0]     # the running episode is not changed
    commands = [env.reset(seed=s)[1]["command"] for s in range(100)]
    walking = [c for c in commands if c > 0]
    assert 0.10 <= min(walking) and max(walking) <= 0.15 and 0 < len(walking) < 100
    assert env.cfg["push"]["force"] == [1, 2]
    env.set_level(levels[0])                      # relative to the stage, not to level 3
    env.reset(seed=0)
    assert env.cfg["push"]["force"] == [0, 0]
    with pytest.raises(KeyError):
        env.set_level({"reward": {}})


@pytest.mark.parametrize("direction", [1, -1])
def test_drift_penalty_equals_the_final_deviation_and_is_refunded_when_turning_back(direction, monkeypatch):
    env = BipedEnv(config=quiet_config("first_steps"))
    env.reset(seed=0, options={"command": 0.1})
    start, weight = env.robot.heading, env.cfg["reward"]["weights"]["heading_drift"]
    paid = []
    for turned in (0.1, 0.3, 0.2, 0.0, -0.1):
        monkeypatch.setattr(type(env.robot), "heading",
                            property(lambda self, h=start + direction * turned: h))
        paid.append(env.step(zero(env))[4]["reward_terms"]["heading_drift"])
    assert np.cumsum(paid) == pytest.approx(weight * np.array([0.1, 0.3, 0.2, 0.0, 0.1]))


def test_heading_is_positive_to_the_left():
    robot = BipedEnv("stand").robot
    robot.data.qpos[3:7] = np.cos(0.25), 0, 0, np.sin(0.25)
    mujoco.mj_forward(robot.model, robot.data)
    assert robot.heading == pytest.approx(0.5)
