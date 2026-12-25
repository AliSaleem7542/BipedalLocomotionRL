"""M3: training, saving, resuming and evaluating really use the learned network."""
import csv
import json

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from bipedal_rl import runs
from bipedal_rl.evaluation.evaluate import (
    compare_pairs, frozen_controller, policy_controller, run_episodes, summarize,
    zero_controller)
from bipedal_rl.evaluation.plots import plot_learning_curves
from bipedal_rl.evaluation.push_test import push_test, push_trials, training_forces
from bipedal_rl.training.callbacks import CsvLog
from bipedal_rl.training.guard import ResourceGuard
from bipedal_rl.training.train import copy_run, load_ppo_config, resume_model, train

TINY = dict(steps_per_env=128, minibatch=128, epochs=2, eval_every=512, eval_episodes=2,
            checkpoint_every=512, keep_checkpoints=2, hidden_layers=[16, 16])


def weights(model):
    return torch.cat([p.detach().flatten() for p in model.policy.parameters()]).numpy()


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("runs") / "tiny"
    config = runs.create_run(folder, "balance", load_ppo_config(**TINY), seed=0)
    model = train(folder, config, 2048)
    return folder, config, model


def test_ppo_uses_cpu_and_four_sequential_environments():
    config = load_ppo_config()
    assert config["envs"] == 4
    assert config["envs"] * config["steps_per_env"] % config["minibatch"] == 0


def test_run_folder_is_complete(run):
    folder, config, model = run
    assert model.device.type == "cpu"
    saved = json.loads((folder / "config.json").read_text())
    assert saved == json.loads(json.dumps(config))
    assert saved["git_commit"] and saved["versions"]["torch"]
    assert "<mujoco" in (folder / "robot.xml").read_text()
    steps = [runs.checkpoint_step(p) for p in runs.checkpoints(folder)]
    assert steps == [0, 1536, 2048]        # untrained + the newest two
    assert runs.find_checkpoint(folder, "best").exists()
    assert [int(r["steps"]) for r in rows(folder / "progress.csv")] == [512, 1024, 1536, 2048]
    assert [int(r["steps"]) for r in rows(folder / "evaluations.csv")] == [0, 512, 1024, 1536, 2048]


def test_training_changes_the_weights(run):
    folder, _, model = run
    untrained = PPO.load(runs.find_checkpoint(folder, "untrained"), device="cpu")
    assert untrained.num_timesteps == 0
    assert np.abs(weights(model) - weights(untrained)).max() > 1e-3


def test_reloaded_policy_is_identical(run):
    folder, _, model = run
    loaded = PPO.load(runs.find_checkpoint(folder), device="cpu")
    assert loaded.num_timesteps == 2048
    assert np.array_equal(weights(loaded), weights(model))
    obs = np.random.default_rng(0).uniform(-1, 1, (50, 30)).astype(np.float32)
    assert np.array_equal(loaded.predict(obs, deterministic=True)[0],
                          model.predict(obs, deterministic=True)[0])


def test_progress_log_reports_real_measurements(run):
    folder, _, _ = run
    for row in rows(folder / "progress.csv"):
        assert float(row["steps_per_second"]) > 0 and 50 < float(row["memory_mib"]) < 2000
        assert float(row["learn_seconds"]) > 0 and np.isfinite(float(row["value_loss"]))
        assert float(row["term/upright"]) > 0


def test_resume_continues_where_training_stopped(tmp_path):
    folder = tmp_path / "resumed"
    config = runs.create_run(folder, "stand", load_ppo_config(**TINY), seed=3)
    first = train(folder, config, 512)

    restored = resume_model(folder, runs.load_run(folder))
    assert restored.num_timesteps == 512
    assert np.array_equal(weights(restored), weights(first))
    before = first.policy.optimizer.state_dict()["state"]
    after = restored.policy.optimizer.state_dict()["state"]
    assert before and all(torch.equal(before[k]["exp_avg"], after[k]["exp_avg"]) for k in before)

    second = train(folder, runs.load_run(folder), 512, resume=True)
    assert second.num_timesteps == 1024
    assert not np.array_equal(weights(second), weights(first))
    assert [int(r["steps"]) for r in rows(folder / "progress.csv")] == [512, 1024]
    # New random episodes, not a replay of the first ones.
    a, b = (r["reward"] for r in rows(folder / "progress.csv"))
    assert a != b


def test_resuming_discards_log_rows_after_the_checkpoint(tmp_path):
    log = CsvLog(tmp_path / "log.csv", 0)
    for step in (100, 200, 300):
        log.write({"steps": step, "reward": 1.0})
    CsvLog(tmp_path / "log.csv", 200)
    assert [r["steps"] for r in rows(tmp_path / "log.csv")] == ["100", "200"]


def test_resuming_keeps_the_columns_of_an_older_log(tmp_path):
    CsvLog(tmp_path / "log.csv", 0).write({"steps": 100, "reward": 1.0})
    CsvLog(tmp_path / "log.csv", 100).write({"steps": 200, "new": 9, "reward": 2.0})
    assert rows(tmp_path / "log.csv")[1] == {"steps": "200", "reward": "2.0"}


def test_push_trials_cover_every_condition_once():
    trials = push_trials(forces=(2.0, 5.0), starts=3)
    assert len(trials) == len(set(trials)) == 2 * 8 * 3


def test_push_test_uses_the_forces_the_run_was_trained_on(run):
    assert training_forces(run[1]) == (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)


def test_recovery_rate_counts_only_the_push_before_a_fall():
    base = {"seconds": 1.0, "reward": 0.0, "speed": 0.0, "command": 0.0}
    results = [base | {"survived": True, "pushes": 3, "fall_reason": None},
               base | {"survived": False, "pushes": 2, "fall_reason": "tilt"},
               base | {"survived": False, "pushes": 0, "fall_reason": "tilt"}]
    assert summarize(results)["recovery"] == pytest.approx(4 / 5)
    assert compare_pairs([1, 1, 0, 0], [1, 0, 1, 0]) == \
        "only the policy survived 1, only the other 1"


def test_frozen_controller_ignores_the_sensors(run):
    folder, config, model = run
    frozen = frozen_controller(model, config)
    a, b = frozen(np.zeros((1, 30)), 6), frozen(np.ones((4, 30)), 6)
    assert a.shape == (1, 6) and b.shape == (4, 6) and np.array_equal(a[0], b[3])


def test_push_test_and_plots_run_on_a_real_run(run):
    folder, config, model = run
    results = push_test(config, {"policy": policy_controller(model), "zero": zero_controller},
                        forces=(1.0, 15.0), starts=1)
    assert results["zero"][:8].all() and not results["zero"][8:].any()
    assert plot_learning_curves(folder).stat().st_size > 10_000


def test_interrupt_saves_a_resumable_checkpoint(tmp_path, monkeypatch):
    from bipedal_rl.training import callbacks

    folder = tmp_path / "interrupted"
    config = runs.create_run(folder, "stand", load_ppo_config(**TINY), seed=0)
    original, calls = callbacks.RunCallback._on_step, []

    def interrupt(self):
        calls.append(1)
        if len(calls) == 200:
            raise KeyboardInterrupt
        return original(self)

    monkeypatch.setattr(callbacks.RunCallback, "_on_step", interrupt)
    train(folder, config, 5000)
    assert runs.checkpoint_step(runs.find_checkpoint(folder)) == 800
    assert resume_model(folder, config).num_timesteps == 800


def test_a_run_is_never_overwritten(run):
    folder, config, _ = run
    with pytest.raises(FileExistsError):
        runs.create_run(folder, "stand", config["ppo"], seed=0)


# -- the network, and nothing else, moves the robot --------------------------
def network_by_hand(model, obs):
    """Recompute the policy's mean action from the raw weight matrices."""
    p = {k: v.numpy() for k, v in model.policy.state_dict().items()}
    x = obs
    for layer in (0, 2):
        x = np.tanh(x @ p[f"mlp_extractor.policy_net.{layer}.weight"].T
                    + p[f"mlp_extractor.policy_net.{layer}.bias"])
    return np.clip(x @ p["action_net.weight"].T + p["action_net.bias"], -1, 1)


def test_motor_commands_come_from_the_trained_weights(run):
    """During evaluation, every joint target equals the hand-computed network output."""
    folder, config, _ = run
    model = PPO.load(runs.find_checkpoint(folder), device="cpu")
    env = runs.make_env(config)
    seen = []
    step = env.step

    def spy(action):
        expected = network_by_hand(model, env._obs)
        result = step(action)
        target = np.clip(env.robot.nominal + env._action_scale * expected,
                         env.robot.joint_low, env.robot.joint_high)
        seen.append(np.abs(env.robot.data.ctrl - target).max())
        return result

    env.step = spy
    run_episodes(lambda: env, policy_controller(model), episodes=2, batch=1)
    assert len(seen) > 50
    assert max(seen) < 1e-5


def test_changing_the_weights_changes_the_motion(run):
    folder, config, _ = run

    def outcome(model):
        return [r["reward"] for r in run_episodes(
            lambda: runs.make_env(config), policy_controller(model), episodes=3)]

    model = PPO.load(runs.find_checkpoint(folder), device="cpu")
    normal = outcome(model)
    assert outcome(model) == normal
    with torch.no_grad():
        model.policy.action_net.bias += 0.3
    assert outcome(model) != normal


def test_evaluation_metrics():
    from bipedal_rl.envs import BipedEnv

    results = run_episodes(lambda: BipedEnv("stand"), zero_controller, episodes=3, batch=2)
    assert [r["seed"] for r in results] == [10_000, 10_001, 10_002]
    s = summarize(results)
    assert s["survival"] == 1.0 and s["seconds"] == pytest.approx(10) and s["falls"] == {}


def test_persistent_exploration_trains_saves_and_resumes(tmp_path):
    folder = tmp_path / "sde"
    ppo = load_ppo_config(**TINY, sde={"enabled": True})
    config = runs.create_run(folder, "balance_capture", ppo, seed=0)
    model = train(folder, config, 512)
    assert model.use_sde and model.sde_sample_freq == 5
    # The logged noise is that of the visited states, not of an emptied buffer.
    assert 0.2 < float(rows(folder / "progress.csv")[-1]["action_std"]) < 0.8
    restored = resume_model(folder, runs.load_run(folder))
    assert restored.use_sde and np.array_equal(weights(restored), weights(model))

    # With noise, actions keep the same offset for 5 steps; then it changes.
    controller, obs = policy_controller(restored, noise=True), np.full((1, 30), 0.2, np.float32)
    actions = [controller(obs, 6) for _ in range(6)]
    assert all(np.array_equal(actions[0], a) for a in actions[1:5])
    assert not np.array_equal(actions[0], actions[5])


def test_runs_saved_before_a_setting_existed_still_load(tmp_path):
    folder = tmp_path / "old"
    config = runs.create_run(folder, "balance", load_ppo_config(**TINY), seed=0)
    del config["env"]["reward"]["weights"]["capture_point"], config["ppo"]["sde"]
    (folder / "config.json").write_text(json.dumps(config))
    loaded = runs.load_run(folder)
    assert loaded["env"]["reward"]["weights"]["capture_point"] == 0
    assert loaded["ppo"]["sde"]["enabled"] is False
    runs.make_env(loaded).reset(seed=0)


def test_both_exploration_methods_start_with_the_same_noise_level():
    from bipedal_rl.envs.config import load_stage
    from bipedal_rl.robot import load_config
    from bipedal_rl.training.train import new_model

    levels = []
    for enabled in (False, True):
        model = new_model({"env": load_stage("balance"), "robot": load_config(), "seed": 0,
                           "ppo": load_ppo_config(sde={"enabled": enabled})})
        env = model.get_env()
        obs, rng = [env.reset()], np.random.default_rng(0)
        for _ in range(100):
            obs.append(env.step(rng.uniform(-0.4, 0.4, (4, 6)))[0])
        with torch.no_grad():
            distribution = model.policy.get_distribution(torch.as_tensor(np.concatenate(obs)))
        levels.append(float(distribution.distribution.stddev.mean()))
    assert levels[0] == pytest.approx(levels[1], rel=0.05)


class FakeLaptop:
    """Scripted sensors: each check consumes one second."""

    def __init__(self, temperatures, throttles=(), memory=4000):
        self.temperatures, self.throttles, self.available = list(temperatures), dict(throttles), memory
        self.now, self.count, self.log = 0, 0, []

    def temperature(self):
        return self.temperatures[min(self.now, len(self.temperatures) - 1)]

    def throttling(self):
        self.count = max(self.count, max((n for t, n in self.throttles.items() if t <= self.now), default=0))
        return self.count

    def guard(self):
        settings = load_ppo_config()["guard"]
        return ResourceGuard(settings, self.log.append, temperature=self.temperature,
                             throttling=self.throttling, memory=lambda: self.available,
                             clock=lambda: self.now, sleep=self.sleep)

    def sleep(self, seconds):
        self.now += seconds

    def run(self, seconds):
        guard = self.guard()
        while self.now < seconds:
            reason = guard.check()
            if reason:
                return guard, reason
            self.now += 1
        return guard, None


def test_guard_ignores_short_peaks():
    guard, reason = FakeLaptop(([70] * 5 + [95] * 8) * 5).run(60)
    assert guard.pauses == 0 and reason is None and guard.peak == 95


def test_guard_pauses_when_heat_is_sustained_and_then_continues():
    laptop = FakeLaptop([80] * 10 + [93] * 20 + [60] * 100)
    guard, reason = laptop.run(100)
    assert guard.pauses == 1 and reason is None
    assert "above 90 C" in laptop.log[0] and "resuming" in laptop.log[1]


def test_guard_pauses_at_once_on_thermal_throttling():
    laptop = FakeLaptop([60] * 200, throttles={20: 3})
    guard, reason = laptop.run(21)
    assert guard.pauses == 1 and reason is None
    assert laptop.now >= 80   # rested for 60 s although the sensor looked cool


def test_guard_stops_when_pausing_does_not_help():
    _, reason = FakeLaptop([95] * 2000).run(1500)
    assert reason == "the CPU did not cool down"
    throttles = {t: t for t in range(10, 500, 10)}
    guard, reason = FakeLaptop([60] * 600, throttles=throttles).run(500)
    assert guard.pauses == 4 and "overheating again" in reason


def test_guard_stops_when_memory_runs_low():
    assert "memory" in FakeLaptop([50] * 9, memory=100).run(5)[1]


def test_stopping_saves_and_early_stopping_works(tmp_path):
    folder = tmp_path / "early"
    ppo = load_ppo_config(**TINY, early_stopping={"patience": 512, "min_survival_gain": 2.0})
    config = runs.create_run(folder, "balance", ppo, seed=0)
    model = train(folder, config, 20_000)
    assert model.num_timesteps < 6000
    assert "no validation progress" in (folder / "events.log").read_text()
    assert runs.checkpoint_step(runs.find_checkpoint(folder)) == model.num_timesteps
    log = rows(folder / "push_validation.csv")
    assert float(log[0]["holding_still/forward_4N"]) == 0 and int(log[0]["steps"]) == 0


def test_resuming_keeps_the_early_stopping_standard(tmp_path):
    """Progress is judged against the whole run, not only since the last resume."""
    folder = tmp_path / "standard"
    ppo = load_ppo_config(**TINY, early_stopping={"patience": 1024, "min_survival_gain": 2.0})
    config = runs.create_run(folder, "balance", ppo, seed=0)
    train(folder, config, 512)
    for name, column in (("evaluations.csv", "survival"), ("push_validation.csv", "policy/forward_3N")):
        data = rows(folder / name)
        assert [int(r["steps"]) for r in data] == [0, 512]
        # Pretend that the best result so far came at step 0.
        data[0][column], data[1][column] = "1.0", "0.0"
        (folder / name).unlink()
        log = CsvLog(folder / name, 512)
        for r in data:
            log.write(r)
    model = train(folder, runs.load_run(folder), 20_000, resume=True)
    assert model.num_timesteps == 1024 + 4   # stopped by the evaluation at 1024
    assert [int(r["steps"]) for r in rows(folder / "evaluations.csv")][:3] == [0, 512, 1024]


def test_continuing_in_a_copy_leaves_the_original_untouched(run, tmp_path, monkeypatch):
    folder, _, _ = run
    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path)
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    copy = copy_run(folder, "copy")
    model = train(copy, runs.load_run(copy), 1024, resume=True)
    assert model.num_timesteps == 3072
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before


def test_sign_test():
    from bipedal_rl.evaluation.compare import sign_test

    assert sign_test(11, 4) == pytest.approx(0.1185, abs=1e-3)
    assert sign_test(9, 0) == pytest.approx(0.0039, abs=1e-4)
    assert sign_test(0, 0) == 1.0
