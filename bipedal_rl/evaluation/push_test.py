"""Controlled push-recovery test: is the policy reacting, or just standing?

    python -m bipedal_rl.evaluation.push_test runs/<name> [--checkpoint best]

Every controller gets the same trials: one 0.1 s push after 1 s of standing, from
8 directions, at strengths spanning the run's own training range, from several
slightly different starts. A trial succeeds if the robot is still up 4 s after the push began.

    trained policy   the network, reading its sensors
    frozen pose      the network's own average action while standing, held
                     constant. Same stance, no reactions
    zero action      the nominal pose

If the policy beats the frozen pose, its reactions matter. If they tie, it has
at most found a sturdier stance.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from .. import runs
from ..envs.config import load_stage, merge
from .evaluate import (
    compare_pairs, frozen_controller, policy_controller, run_episodes, zero_controller)

DIRECTIONS = ("forward", "forward-left", "left", "back-left",
              "backward", "back-right", "right", "forward-right")
PUSH_TIME = 1.0
FIRST_SEED = 40_000


def training_forces(config):
    """The push range the run was trained on, in steps of 0.5 N."""
    low, high = config["env"]["push"]["force"]
    return tuple(np.arange(low, high + 0.01, 0.5))


def push_trials(forces, starts, directions=range(len(DIRECTIONS))):
    """(force, direction index, start index) of every trial, in order."""
    return [(f, d, s) for f in forces for d in directions for s in range(starts)]


def push_test(config, controllers, forces, starts, directions=range(len(DIRECTIONS)),
              first_seed=FIRST_SEED, command=0.0) -> dict[str, np.ndarray]:
    """Success of every trial (in `push_trials` order) for each controller.
    With a `command` the robot is told to walk at that speed throughout."""
    from ..envs import BipedEnv

    trials = push_trials(forces, starts, directions)
    settings = merge(load_stage("stand"), {
        "episode_seconds": PUSH_TIME + 4.0, "observation": config["env"]["observation"],
        "target": {"distance": [100.0, 100.0], "angle": 0.0}})   # if used: straight ahead

    def options(i):
        force, direction, _ = trials[i]
        angle = direction * 2 * math.pi / len(DIRECTIONS)
        return {"command": command, "push": {"force": (force * math.cos(angle), force * math.sin(angle)),
                         "time": PUSH_TIME}}

    return {name: np.array([r["survived"] for r in run_episodes(
                lambda: BipedEnv(config=settings, robot_config=config["robot"]),
                controller, len(trials), first_seed, options=options)])
            for name, controller in controllers.items()}


def main():
    import torch
    from stable_baselines3 import PPO

    from .plots import plot_push_recovery

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", default="latest")
    parser.add_argument("--starts", type=int, default=5, help="trials per force and direction")
    args = parser.parse_args()

    torch.set_num_threads(1)
    config = runs.load_run(args.run)
    path = runs.find_checkpoint(args.run, args.checkpoint)
    model = PPO.load(path, device="cpu")
    forces = training_forces(config)
    results = push_test(config, {"trained policy": policy_controller(model),
                                 "frozen pose": frozen_controller(model, config),
                                 "zero action": zero_controller}, forces, args.starts)
    trials = push_trials(forces, args.starts)
    force = np.array([t[0] for t in trials])
    direction = np.array([t[1] for t in trials])

    print(f"checkpoint {path}  sha256 {runs.file_hash(path)}\n{len(trials)} trials per controller\n")
    print("| Recovered | all | " + " | ".join(f"{f:g} N" for f in forces) + " |")
    print("|---" * (len(forces) + 2) + "|")
    for name, ok in results.items():
        cells = [f"{ok[force == f].mean():.0%}" for f in forces]
        print(f"| {name} | {ok.mean():.0%} | " + " | ".join(cells) + " |")
    print("\n| Recovered | " + " | ".join(DIRECTIONS) + " |")
    print("|---" * (len(DIRECTIONS) + 1) + "|")
    for name, ok in results.items():
        cells = [f"{ok[direction == d].mean():.0%}" for d in range(len(DIRECTIONS))]
        print(f"| {name} | " + " | ".join(cells) + " |")
    trained = results["trained policy"]
    print()
    for name in ("frozen pose", "zero action"):
        print(f"identical trials, against {name}: {compare_pairs(trained, results[name])}")

    with (args.run / "push_test.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["force", "direction", "start", *results])
        for (f_, d, s), *ok in zip(trials, *results.values()):
            writer.writerow([f_, DIRECTIONS[d], s, *map(int, ok)])
    print("saved", plot_push_recovery(
        args.run, forces, {n: [ok[force == f].mean() for f in forces] for n, ok in results.items()},
        DIRECTIONS, {n: [ok[direction == d].mean() for d in range(len(DIRECTIONS))]
                     for n, ok in results.items()}))


if __name__ == "__main__":
    main()
