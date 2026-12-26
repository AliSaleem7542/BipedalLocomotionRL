"""M5: gait measurement, starting from another policy, and the curriculum."""
import csv
import json

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from bipedal_rl import runs
from bipedal_rl.envs import BipedEnv
from bipedal_rl.evaluation.evaluate import run_episodes, zero_controller
from bipedal_rl.evaluation.gait import GaitRecorder, summarize_gait
from bipedal_rl.training import callbacks
from bipedal_rl.training.train import (
    load_ppo_config, measure_action_std, new_model, resume_model, train)

TINY = dict(steps_per_env=128, minibatch=128, epochs=2, eval_every=512, eval_episodes=2,
            checkpoint_every=512, hidden_layers=[16, 16], sde={"enabled": True})


class FakeRobot:
    """Feet and torso placed by hand."""
    _torso, _feet = 0, {0: 0, 1: 1}
    tilt = 0.0

    def __init__(self, turn=0.0):
        c, s = np.cos(turn), np.sin(turn)
        self.turn = np.array([[c, -s], [s, c]])
        rot = np.eye(3)
        rot[:2, :2] = self.turn
        self.data = type("Data", (), {"xmat": rot.reshape(1, 9), "geom_xpos": np.zeros((2, 3))})()
        self.torso_pos = np.zeros(3)

    def foot_speeds(self):
        return np.zeros(2)


def gait(pattern, turn=0.0):
    """`pattern`: (contact, left foot x, right foot x) per control step, along the heading."""
    robot = FakeRobot(turn)
    env = type("Env", (), {"dt": 0.02, "robot": robot})()
    recorder = GaitRecorder(env)
    for contact, *x in pattern:
        for i in range(2):
            robot.data.geom_xpos[i, :2] = robot.turn @ [x[i], 0]
        robot.torso_pos = np.array([*(robot.turn @ [np.mean(x), 0]), 0.0])
        recorder.observe(env, {"foot_contact": np.array(contact)})
    return recorder.result()


def swing(foot, start, end, steps=5):
    """One foot moves from x=start[foot] to `end`; then both are down for a moment."""
    contact, x = [True, True], list(start)
    contact[foot] = False
    x[foot] = end
    return [(contact, *start)] * steps + [((True, True), *x)] * 3


@pytest.mark.parametrize("turn", [0.0, 2.0])
def test_alternating_forward_steps_are_counted(turn):
    result = gait(swing(0, (0, 0), 0.03) + swing(1, (0.03, 0), 0.06) + swing(0, (0.03, 0.06), 0.09), turn)
    assert (result["forward_steps"], result["changes"]) == (3, 2)
    assert result["step_length"] == pytest.approx((0.03 + 0.06 + 0.06) / 3)
    assert result["net_forward"] == pytest.approx(0.075) and result["net_left"] == pytest.approx(0)


def test_movements_that_are_not_steps_are_not_counted():
    down = ((True, True), 0, 0)
    in_place = [down] + swing(0, (0, 0), 0.0) + swing(1, (0, 0), 0.0)
    assert gait(in_place)["forward_steps"] == 0 and gait(in_place)["swings"] == 2
    assert gait([down] + swing(0, (0, 0), -0.05))["forward_steps"] == 0             # backwards
    assert gait([down] + swing(0, (0, 0), 0.05, steps=2))["swings"] == 0            # flicker
    hop = [down] + [((False, False), 0, 0)] * 5 + [((True, True), 0.05, 0.05)]
    assert gait(hop)["forward_steps"] == 0
    one_leg = gait([down] + swing(0, (0, 0), 0.03) + swing(0, (0.03, 0), 0.06))
    assert (one_leg["forward_steps"], one_leg["changes"]) == (2, 0)                 # no alternation


def test_standing_still_does_not_count_as_walking():
    results = run_episodes(lambda: BipedEnv("first_steps"), zero_controller, 3, gait=True)
    summary = summarize_gait(results)
    assert summary["steps_per_10s"] == 0 and summary["alternation"] == 0
    assert abs(summary["net_forward"]) < 0.02


def weights(model, *parts):
    return {k: v.clone() for k, v in model.policy.state_dict().items() if any(p in k for p in parts)}


ACTOR, CRITIC = ("policy_net", "action_net", "log_std"), ("value_net",)


@pytest.fixture
def warm(tmp_path, monkeypatch):
    """A small balance run and the configuration of a walking run that starts from it."""
    monkeypatch.setattr(runs, "ROOT", tmp_path)
    source = tmp_path / "source"
    source_config = runs.create_run(source, "balance", load_ppo_config(**TINY), seed=0)
    train(source, source_config, 512)
    folder = tmp_path / "walk"
    config = runs.create_run(folder, "first_steps", load_ppo_config(
        **TINY, critic_warmup_steps=1024, learning_rate_final=1e-4, initial_action_std=0.32,
        push_validation={"forces": [2.0], "directions": ["left", "forward"], "walking": True}), seed=0)
    config["env"]["curriculum"]["episodes"] = 2
    best = runs.find_checkpoint(source, "best")
    config["init"] = {"checkpoint": str(best.relative_to(tmp_path)), "sha256": runs.file_hash(best)}
    (folder / "config.json").write_text(json.dumps(config))
    return source, folder, config


def test_a_run_can_start_from_another_policy(warm):
    source, folder, config = warm
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    model, original = new_model(config), PPO.load(runs.find_checkpoint(source, "best"), device="cpu")
    obs = np.random.default_rng(0).normal(size=(20, 30)).astype(np.float32)
    assert np.array_equal(model.predict(obs, deterministic=True)[0],
                          original.predict(obs, deterministic=True)[0])
    std = measure_action_std(model, lambda: runs.make_env(config))
    assert std == pytest.approx(0.32, rel=0.1)
    assert {p: p.read_bytes() for p in source.rglob("*") if p.is_file()} == before
    config["init"]["sha256"] = "0" * 12
    with pytest.raises(ValueError, match="changed"):
        new_model(config)


def test_only_the_critic_learns_during_warm_up(warm, monkeypatch):
    _, folder, config = warm
    train(folder, config, 1024)
    first, second = (PPO.load(runs.find_checkpoint(folder, s), device="cpu") for s in ("0", "1024"))
    for name, value in weights(first, *ACTOR).items():
        assert torch.equal(value, weights(second, *ACTOR)[name]), name
    assert any(not torch.equal(v, weights(second, *CRITIC)[k]) for k, v in weights(first, *CRITIC).items())
    train(folder, config, 512, resume=True)
    third = PPO.load(runs.find_checkpoint(folder), device="cpu")
    assert any(not torch.equal(v, weights(third, *ACTOR)[k]) for k, v in weights(second, *ACTOR).items())


def test_learning_rate_decays_and_stays_low_after_resuming(warm):
    _, folder, config = warm
    train(folder, config, 2048)
    with (folder / "progress.csv").open(newline="") as f:
        rates = [float(r["learning_rate"]) for r in csv.DictReader(f)]
    assert rates == sorted(rates, reverse=True) and 1e-4 <= rates[-1] < rates[0] < 3e-4
    assert resume_model(folder, config).lr_schedule(1.0) == pytest.approx(1e-4)


def test_curriculum_moves_up_only_when_mastered_and_survives_resuming(warm, monkeypatch):
    _, folder, config = warm
    train(folder, config, 512)
    levels = list(csv.DictReader((folder / "curriculum.csv").open(newline="")))
    assert {r["level"] for r in levels} == {"1"} and {r["promoted"] for r in levels} == {"False"}

    good = {"steps_per_10s": 20.0, "alternation": 0.9, "speed_ratio": 0.9, "walk_speed": 0.1}
    monkeypatch.setattr(callbacks, "summarize_gait", lambda results: good)
    monkeypatch.setattr(callbacks, "summarize", lambda results: {"reached": 0.0,
        "episodes": 2, "survival": 1.0, "seconds": 10.0, "reward": 1.0, "speed": 0.1, "command": 0.1})
    train(folder, config, 2560, resume=True)
    with (folder / "curriculum.csv").open(newline="") as f:
        levels = [(int(r["level"]), r["promoted"]) for r in csv.DictReader(f)][-5:]
    assert levels == [(1, "True"), (2, "True"), (3, "True"), (4, "False"), (4, "False")]

    callback = callbacks.RunCallback(folder, config)
    model = resume_model(folder, config)
    callback.init_callback(model)
    callback._start_curriculum(model.num_timesteps)
    assert callback.level == 3   # the last level stays
    assert model.get_env().get_attr("_next_cfg")[0]["push"]["force"] == [1.0, 3.0]


def test_levels_the_starting_policy_masters_are_skipped_at_once(warm, monkeypatch):
    _, folder, config = warm
    monkeypatch.setattr(callbacks, "summarize_gait", lambda results: {
        "steps_per_10s": 20.0, "alternation": 0.9, "speed_ratio": 0.9, "walk_speed": 0.1})
    train(folder, config, 512)
    with (folder / "curriculum.csv").open(newline="") as f:
        levels = [(int(r["steps"]), int(r["level"])) for r in csv.DictReader(f)]
    assert levels == [(0, 1), (0, 2), (0, 3), (0, 4), (512, 4)]


def test_best_checkpoint_is_chosen_on_the_hardest_level(warm, monkeypatch):
    _, folder, config = warm
    hardest = iter([5.0, 9.0, 7.0])   # at steps 0, 512 and 1024
    original = callbacks.RunCallback._run_level

    def run_level(self, level, episodes, seed):
        results = original(self, level, episodes, seed)
        if level == -1:
            reward = next(hardest)
            results = [r | {"reward": reward} for r in results]
        return results

    monkeypatch.setattr(callbacks.RunCallback, "_run_level", run_level)
    train(folder, config, 1024)
    best = PPO.load(runs.find_checkpoint(folder, "best"), device="cpu")
    assert best.num_timesteps == 512


def test_training_can_start_at_a_later_level(warm):
    _, folder, config = warm
    config["env"]["curriculum"]["start_level"] = 4
    model = train(folder, config, 512)
    with (folder / "curriculum.csv").open(newline="") as f:
        assert {r["level"] for r in csv.DictReader(f)} == {"4"}
    callback = callbacks.RunCallback(folder, config)
    callback.init_callback(resume_model(folder, config))
    callback._start_curriculum(model.num_timesteps)
    assert callback.level == 3
