"""Repeat the headline tests of the report and save every single trial. No training.

    python scripts/report_data.py [--processes 3]

Only reads the checkpoints in runs/ and writes report/data/<test>.csv, one row per trial,
with the same unseen episodes as the results in PROJECT_PLAN.md. No exploration noise.
A test whose file already exists is skipped. Then: python scripts/report_figures.py
"""
import argparse
import csv
import math
from multiprocessing import get_context

import numpy as np

from bipedal_rl import runs
from bipedal_rl.envs import BipedEnv
from bipedal_rl.envs.config import merge

DATA = runs.ROOT / "report" / "data"
BALANCED = ("exploration_1500k", "balance_sde_seed1", "balance_sde_seed2")
WALKED = ("walk_seed0", "walk_seed1", "walk_seed2")
KEYS = ("run", "checkpoint", "sha256", "seed", "command", "survived", "seconds", "reward", "speed", "pushes",
        "fall_reason")
GAIT = ("forward_steps", "changes", "net_forward", "net_left", "turn", "slip", "stance_difference", "step_length")


def load(run, checkpoint):
    """(saved configuration, controller, hash). Checkpoint None holds the standing pose still."""
    import torch
    from stable_baselines3 import PPO

    from bipedal_rl.evaluation.evaluate import frozen_controller, policy_controller, zero_controller

    torch.set_num_threads(1)
    config = runs.load_run(runs.RUNS_DIR / run)
    if checkpoint is None:
        return config, zero_controller, ""
    path = runs.find_checkpoint(runs.RUNS_DIR / run, checkpoint.removesuffix("-frozen"))
    model = PPO.load(path, device="cpu")
    act = frozen_controller(model, config) if checkpoint.endswith("-frozen") else policy_controller(model)
    return config, act, runs.file_hash(path)


def balance(run, checkpoint):
    from bipedal_rl.evaluation.evaluate import run_episodes

    config, act, sha = load(run, checkpoint)
    return sha, KEYS, run_episodes(lambda: BipedEnv("balance", robot_config=config["robot"]), act, 400,
                                   100_000, batch=20)


def walk(run, checkpoint, speed=0.20):
    from bipedal_rl.evaluation.evaluate import run_episodes

    config, act, sha = load(run, checkpoint)
    env = merge(config["env"], {"episode_seconds": 20.0})
    return sha, KEYS + GAIT, run_episodes(lambda: BipedEnv(config=env, robot_config=config["robot"]), act, 100,
                                          73_000, gait=True, options=lambda i: {"command": speed})


def points(run, checkpoint, speed, near, mirror, episodes, first_seed):
    from bipedal_rl.evaluation.mirror import mirrored_controller
    from bipedal_rl.evaluation.point_test import FAR, NEAR, point_test

    config, act, sha = load(run, checkpoint)
    results = point_test(config, mirrored_controller(act) if mirror else act, episodes, speed,
                         first_seed=first_seed, distance=NEAR if near else FAR)
    return sha, KEYS + ("target_distance", "target_angle", "reached", "success"), results


def get_up(run, checkpoint, level):
    from bipedal_rl.evaluation.evaluate import STOOD_SECONDS
    from bipedal_rl.evaluation.get_up_test import FIRST_SEED, _run

    config, _, sha = load(run, checkpoint)
    results = _run((runs.RUNS_DIR / run, checkpoint, 300 if level is None else 100, FIRST_SEED, level))
    for r in results:
        r |= {"level": "lying" if level is None else level + 1, "stood": r["up_time"] >= STOOD_SECONDS}
    return sha, KEYS + ("level", "lying", "up_time", "stood"), results


def paths(run, checkpoint, speed, targets):
    """Where the body went, 10 times a second. `targets` in metres (forward, left), or None: just walk."""
    from bipedal_rl.evaluation.mirror import mirrored_controller

    config, act, sha = load(run, checkpoint)
    act = mirrored_controller(act) if targets else act
    env = BipedEnv(config=merge(config["env"], {"episode_seconds": 30.0 if targets else 20.0}),
                   robot_config=config["robot"])
    rows = []
    for trial, target in enumerate(targets or [None] * 8):
        options = {"command": speed}
        if "steer" in run:
            options["target"] = target or (1000.0, 0.0)
        obs, _ = env.reset(seed=90_000 + trial, options=options)
        start, heading = env.robot.torso_pos[:2].copy(), env.robot.heading
        turn = np.array([[math.cos(heading), math.sin(heading)], [-math.sin(heading), math.cos(heading)]])
        done, step = False, 0
        while not done:
            if step % 5 == 0:
                x, y = turn @ (env.robot.torso_pos[:2] - start)
                rows.append({"trial": trial, "time": round(step * env.dt, 2), "forward": x, "left": y,
                             "target_forward": target[0] if target else "", "target_left": target[1] if target else ""})
            obs, _, fell, ended, info = env.step(act(obs[None], env.action_space.shape[0])[0])
            step += 1
            done = fell or ended or bool(target and info["reached"])
        for r in rows:
            if r["trial"] == trial:
                r |= {"survived": not fell, "reached": bool(info["reached"])}
    return sha, ("run", "checkpoint", "sha256", *rows[0]), rows


def footfalls(run, checkpoint, speed):
    """Which feet touch the floor, 50 times a second, during one 10 s walk."""
    config, act, sha = load(run, checkpoint)
    env = BipedEnv(config=merge(config["env"], {"episode_seconds": 10.0}), robot_config=config["robot"])
    obs, _ = env.reset(seed=90_000, options={"command": speed})
    rows, done = [], False
    while not done:
        obs, _, fell, ended, info = env.step(act(obs[None], env.action_space.shape[0])[0])
        left, right = info["foot_contact"]
        rows.append({"time": round((len(rows) + 1) * env.dt, 2), "left": int(left), "right": int(right)})
        done = fell or ended
    return sha, ("run", "checkpoint", "sha256", "time", "left", "right"), rows


def jobs():
    yield "footfalls", footfalls, ("walk_trial5_500k", "best", 0.20)
    yield "balance__holding_still", balance, ("exploration_1500k", None)
    yield "balance__untrained", balance, ("exploration_1500k", "untrained")
    for run in BALANCED:
        for checkpoint in ("best", "latest", "best-frozen"):
            yield f"balance__{run}__{checkpoint}", balance, (run, checkpoint)
    yield "walk20s__holding_still", walk, ("walk_trial5_500k", None)
    yield "walk20s__balancing_policy", walk, ("walk_trial_500k", "untrained")
    for run, checkpoint in (("walk_trial5_500k", "best"), *((r, "best") for r in WALKED),
                            *((f"{r}_level4", c) for r in WALKED for c in ("best", "latest"))):
        yield f"walk20s__{run}__{checkpoint}", walk, (run, checkpoint)
    for speed in (0.10, 0.15):
        for name, run, checkpoint in (("before", "steer_trial1_500k", "untrained"),
                                      ("trial1", "steer_trial1_500k", "best"),
                                      ("trial2", "steer_trial2_500k", "best")):
            yield f"points__{name}__{speed:.2f}", points, (run, checkpoint, speed, False, False, 200, 100_000)
        for mirror in (False, True):
            for near in (False, True):
                yield (f"mirror__{'with' if mirror else 'without'}__{'near' if near else 'far'}__{speed:.2f}", points,
                       ("steer_trial1_500k", "best", speed, near, mirror, 100, 200_000))
    for trial in (1, 2, 3):
        yield f"getup__trial{trial}__lying", get_up, (f"get_up_trial{trial}_500k", "best", None)
    for checkpoint, name in (("best", "after"), ("untrained", "before")):
        for level in range(8):
            yield f"getup__trial3_{name}__level{level + 1}", get_up, ("get_up_trial3_500k", checkpoint, level)
    ring = [(0.8 * math.cos(a), 0.8 * math.sin(a)) for a in np.radians(np.arange(0, 360, 30))]
    yield "paths__points", paths, ("steer_trial1_500k", "best", 0.10, ring)
    yield "paths__straight_steering", paths, ("steer_trial1_500k", "best", 0.20, None)
    yield "paths__straight_walking", paths, ("walk_trial5_500k", "best", 0.20, None)


def run_job(job):
    name, test, args = job
    sha, keys, results = test(*args)
    temporary = DATA / f"{name}.tmp"
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, keys, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow({"run": args[0], "checkpoint": args[1] or "holding still", "sha256": sha[:12], **r})
    temporary.rename(DATA / f"{name}.csv")
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processes", type=int, default=3)
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs() if not (DATA / f"{j[0]}.csv").exists()]
    with get_context("spawn").Pool(args.processes) as pool:
        for i, name in enumerate(pool.imap_unordered(run_job, todo, chunksize=1), 1):
            print(f"{i}/{len(todo)} {name}", flush=True)


if __name__ == "__main__":
    main()
