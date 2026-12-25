"""Compare several balance runs on identical tests.

    python -m bipedal_rl.evaluation.compare runs/a runs/b runs/c

Every policy faces the same episodes of the plain `balance` stage, scored
with the same reward whatever it was trained with, and the same controlled
pushes of 1-4 N from 8 directions. Holding still is the baseline.

100 episodes cannot separate survival rates less than ~10 points apart; use
--episodes 400 before drawing conclusions.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import comb
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .evaluate import (
    TEST_SEED, frozen_controller, policy_controller, run_episodes, summarize, zero_controller)
from .push_test import DIRECTIONS, push_test, push_trials

FORCES = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
HOLD = "holding still"


def sign_test(wins: int, losses: int) -> float:
    """Two-sided p-value for `wins` against `losses` in paired trials."""
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n)


def evaluate_run(folder: Path | None, starts: int, episodes: int, seed: int):
    """All tests for one run, or for holding still when `folder` is None."""
    import torch
    from stable_baselines3 import PPO

    from .. import runs
    from ..envs import BipedEnv
    from ..robot import load_config

    torch.set_num_threads(1)
    if folder is None:
        config, controllers = {"robot": load_config()}, {"policy": zero_controller}
    else:
        config = runs.load_run(folder)
        model = PPO.load(runs.find_checkpoint(folder), device="cpu")
        controllers = {"policy": policy_controller(model), "frozen": frozen_controller(model, config)}
    outcomes = {name: run_episodes(lambda: BipedEnv("balance", robot_config=config["robot"]), c,
                                   episodes, seed, batch=20)
                for name, c in controllers.items()}
    return outcomes, push_test(config, controllers, FORCES, starts)


def wins_losses(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return int((a & ~b).sum()), int((b & ~a).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--starts", type=int, default=4, help="trials per force and direction")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=TEST_SEED, help="seed of the first episode")
    args = parser.parse_args()
    folders = [None, *args.runs]
    with ProcessPoolExecutor(min(4, len(folders)), mp_context=get_context("spawn")) as pool:
        results = list(pool.map(partial(evaluate_run, starts=args.starts, episodes=args.episodes,
                                        seed=args.seed), folders))
    names = [HOLD] + [f.name for f in args.runs]
    trials = push_trials(FORCES, args.starts)
    force = np.array([t[0] for t in trials])
    direction = np.array([DIRECTIONS[t[1]] for t in trials])

    def survived(i, controller="policy"):
        return [r["survived"] for r in results[i][0][controller]]

    print(f"{args.episodes} identical episodes, no noise, plain balance reward\n")
    print("| Policy | Survived | Pushes recovered | Reward | vs holding still (p) | vs own frozen pose (p) |")
    print("|---|---|---|---|---|---|")
    for i, name in enumerate(names):
        s = summarize(results[i][0]["policy"])
        cells = ["-", "-"]
        if i:
            pairs = (wins_losses(survived(i), survived(0)), wins_losses(survived(i), survived(i, "frozen")))
            cells = [f"{w} to {l} ({sign_test(w, l):.3f})" for w, l in pairs]
        print(f"| {name} | {s['survival']:.0%} | {s['recovery']:.0%} | {s['reward']:.2f} | "
              + " | ".join(cells) + " |")

    cardinal = ("forward", "backward", "left", "right")
    strong = (force >= 3.5) & np.isin(direction, ("forward", "backward"))
    print(f"\nControlled pushes recovered ({len(trials)} each)\n")
    print("| Policy | all | " + " | ".join(cardinal) + " | 3.5-4 N forward/backward |")
    print("|---" * 7 + "|")
    for i, name in enumerate(names):
        ok = results[i][1]["policy"]
        cells = [ok.mean(), *(ok[direction == d].mean() for d in cardinal), ok[strong].mean()]
        print(f"| {name} | " + " | ".join(f"{c:.0%}" for c in cells) + " |")

    path = args.runs[-1].parent / "comparison.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["force", "direction", "start", *names])
        for k, (f_, d, s) in enumerate(trials):
            writer.writerow([f_, DIRECTIONS[d], s, *(int(r[1]["policy"][k]) for r in results)])
    print("\nsaved", path)


if __name__ == "__main__":
    main()
