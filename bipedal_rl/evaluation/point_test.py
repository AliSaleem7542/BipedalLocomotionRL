"""Does the robot walk to a chosen point? The task of a click in the simulator.

    python -m bipedal_rl.evaluation.point_test runs/<name> [--checkpoint best] [--processes 3]

Each trial starts upright with one point 0.5 to 1 m away (or 0.2 to 0.5 m), in any direction. It
succeeds if the robot comes within 10 cm, then stands, and never falls within 30 s.
"Starting policy" is the network before this training: it receives the direction
too, but has not learned to use it. Both are also told to walk straight for 20 s.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from .. import runs
from ..envs import BipedEnv
from ..envs.config import merge
from .evaluate import policy_controller, run_episodes, summarize
from .gait import summarize_gait

FIRST_SEED = 100_000
FAR, NEAR = (0.5, 1.0), (0.2, 0.5)
# Degrees from straight ahead, positive to the left.
SECTORS = {"ahead": (-45, 45), "left": (45, 135), "right": (-135, -45), "behind": (135, 225)}


def random_points(episodes, first_seed=FIRST_SEED, distance=FAR):
    """(distance, angle) of every trial, spread evenly over all directions."""
    rng = np.random.default_rng(first_seed)
    angles = -math.pi + 2 * math.pi * (np.arange(episodes) + rng.random(episodes)) / episodes
    return list(zip(rng.uniform(*distance, episodes), rng.permutation(angles)))


def point_test(config, controller, episodes=200, speed=0.10, seconds=30.0, first_seed=FIRST_SEED,
               distance=FAR):
    points = random_points(episodes, first_seed, distance)
    settings = merge(config["env"], {"episode_seconds": seconds})

    def options(i):
        distance, angle = points[i]
        return {"command": speed, "target": (distance * math.cos(angle), distance * math.sin(angle))}

    results = run_episodes(lambda: BipedEnv(config=settings, robot_config=config["robot"]),
                           controller, episodes, first_seed, options=options)
    for r, (distance, angle) in zip(results, points):
        r |= {"target_distance": distance, "target_angle": math.degrees(angle),
              "success": bool(r["reached"] and r["survived"])}
    return results


def straight_test(config, controller, episodes=100, speed=0.10, seconds=20.0, first_seed=FIRST_SEED + 5000):
    settings = merge(config["env"], {"episode_seconds": seconds})
    results = run_episodes(lambda: BipedEnv(config=settings, robot_config=config["robot"]), controller,
                           episodes, first_seed, gait=True,
                           options=lambda i: {"command": speed, "target": (1000.0, 0.0)})
    return summarize(results) | summarize_gait(results)


def point_line(name, config, act, episodes, speed, distance):
    r = point_test(config, act, episodes, speed, distance=distance)
    sectors = {s: [x["success"] for x in r if low <= (x["target_angle"] + 135) % 360 - 135 < high]
               for s, (low, high) in SECTORS.items()}
    return (f"{name}, points {distance[0]:.1f}-{distance[1]:.1f} m away at {speed:.2f} m/s: "
            f"success {np.mean([x['success'] for x in r]):.1%}, fell {np.mean([not x['survived'] for x in r]):.1%};  "
            + ", ".join(f"{s} {np.mean(k):.0%}" for s, k in sectors.items() if k))


def straight_line(name, config, act, episodes, speed, _):
    s = straight_test(config, act, episodes // 2, speed)
    return (f"{name}, straight 20 s at {speed:.2f} m/s: survival {s['survival']:.0%}, speed {s['speed']:.3f}, "
            f"alternation {s['alternation']:.0%}, turned {s['turn']:.0f} deg, sideways {s['sideways']:.2f} m")


def _run(job):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    line, run, name, checkpoint, *rest = job
    act = policy_controller(PPO.load(runs.find_checkpoint(run, checkpoint), device="cpu"))
    return line(name, runs.load_run(run), act, *rest)


def main():
    from multiprocessing import get_context

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--processes", type=int, default=1)
    args = parser.parse_args()
    path = runs.find_checkpoint(args.run, args.checkpoint)
    print(f"checkpoint {path}  sha256 {runs.file_hash(path)}", flush=True)
    jobs = [(line, args.run, name, checkpoint, args.episodes, speed, distance)
            for name, checkpoint in (("trained policy", args.checkpoint), ("starting policy", "untrained"))
            for line, speed, distance in (
                (point_line, 0.10, FAR), (point_line, 0.15, FAR), (point_line, 0.10, NEAR),
                (point_line, 0.15, NEAR), (straight_line, 0.10, None), (straight_line, 0.20, None))]
    with get_context("spawn").Pool(args.processes) as pool:
        for text in pool.imap(_run, jobs, chunksize=1):
            print(text, flush=True)


if __name__ == "__main__":
    main()
