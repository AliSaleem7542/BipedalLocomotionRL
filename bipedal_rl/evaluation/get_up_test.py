"""Can the robot stand up from the floor by itself?

    python -m bipedal_rl.evaluation.get_up_test runs/<name> [--checkpoint best] [--processes 3]

Every trial starts lying in a random position. It succeeds if the robot stands (less than
20 degrees of lean, at least 85% of its height, only the feet on the floor) without
interruption for the last second or longer. Compared, on identical starts, with the same
network before training and with motors that hold the standing pose. Then the same for the
starts of each training level (from leaning to lying), for the trained policy only.
"""
import argparse
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .. import runs
from ..envs import BipedEnv
from ..envs.config import merge
from .evaluate import STOOD_SECONDS, policy_controller, run_episodes, zero_controller

FIRST_SEED = 300_000


def _run(job):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    run, checkpoint, episodes, first_seed, level = job
    act = (policy_controller(PPO.load(runs.find_checkpoint(run, checkpoint), device="cpu"))
           if checkpoint else zero_controller)
    config = runs.load_run(run)
    env = config["env"] if level is None else merge(config["env"], config["env"]["curriculum"]["levels"][level])
    return run_episodes(lambda: BipedEnv(config=env, robot_config=config["robot"]), act, episodes, first_seed)


def describe(results) -> str:
    groups = defaultdict(list)
    for r in results:
        groups[r["lying"]].append(r["up_time"] >= STOOD_SECONDS)
    every = [x for g in groups.values() for x in g]
    needed = [r["seconds"] - r["up_time"] for r in results if r["up_time"] >= STOOD_SECONDS]
    return (f"stood up {np.mean(every):.1%} of {len(every)}"
            + (f", typically after {np.median(needed):.1f} s" if needed else "") + ";  from: "
            + ", ".join(f"{k or 'not down yet'} {np.mean(v):.0%} ({len(v)})" for k, v in sorted(groups.items(), key=str)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--processes", type=int, default=1)
    args = parser.parse_args()
    path = runs.find_checkpoint(args.run, args.checkpoint)
    print(f"checkpoint {path}  sha256 {runs.file_hash(path)}", flush=True)
    jobs = [(args.run, c, args.episodes, FIRST_SEED, None) for c in (args.checkpoint, "untrained", None)]
    levels = range(len(runs.load_run(args.run)["env"]["curriculum"]["levels"]))
    jobs += [(args.run, args.checkpoint, args.episodes // 3, FIRST_SEED, level) for level in levels]
    names = ["trained policy", "before training", "holding the standing pose",
             *(f"trained policy, starts of level {level + 1}" for level in levels)]
    with get_context("spawn").Pool(args.processes) as pool:
        for name, results in zip(names, pool.imap(_run, jobs, chunksize=1)):
            print(f"{name}: {describe(results)}", flush=True)


if __name__ == "__main__":
    main()
