"""Does the robot walk to a chosen point? The task of a click in the simulator.

    python -m bipedal_rl.evaluation.point_test runs/<name> [--checkpoint best]

Each trial starts upright with one point 0.5 to 1 m away, in any direction. It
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
SECTORS = ("ahead (0-45)", "side (45-135)", "behind (135-180)")


def random_points(episodes, first_seed=FIRST_SEED):
    """(distance, angle) of every trial, spread evenly over all directions."""
    rng = np.random.default_rng(first_seed)
    angles = -math.pi + 2 * math.pi * (np.arange(episodes) + rng.random(episodes)) / episodes
    return list(zip(rng.uniform(0.5, 1.0, episodes), rng.permutation(angles)))


def point_test(config, controller, episodes=200, speed=0.10, seconds=30.0, first_seed=FIRST_SEED):
    points = random_points(episodes, first_seed)
    settings = merge(config["env"], {"episode_seconds": seconds})

    def options(i):
        distance, angle = points[i]
        return {"command": speed, "target": (distance * math.cos(angle), distance * math.sin(angle))}

    results = run_episodes(lambda: BipedEnv(config=settings, robot_config=config["robot"]),
                           controller, episodes, first_seed, options=options)
    for r, (distance, angle) in zip(results, points):
        r |= {"target_distance": distance, "target_angle": abs(math.degrees(angle)),
              "success": bool(r["reached"] and r["survived"])}
    return results


def straight_test(config, controller, episodes=100, speed=0.10, seconds=20.0, first_seed=FIRST_SEED + 5000):
    settings = merge(config["env"], {"episode_seconds": seconds})
    results = run_episodes(lambda: BipedEnv(config=settings, robot_config=config["robot"]), controller,
                           episodes, first_seed, gait=True,
                           options=lambda i: {"command": speed, "target": (1000.0, 0.0)})
    return summarize(results) | summarize_gait(results)


def main():
    import torch
    from stable_baselines3 import PPO

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = runs.load_run(args.run)
    path = runs.find_checkpoint(args.run, args.checkpoint)
    print(f"checkpoint {path}  sha256 {runs.file_hash(path)}")
    for name, file in (("trained policy", path), ("starting policy", runs.find_checkpoint(args.run, "untrained"))):
        act = policy_controller(PPO.load(file, device="cpu"))
        for speed in (0.10, 0.15):
            r = point_test(config, act, args.episodes, speed)
            sectors = [[x["success"] for x in r if low <= x["target_angle"] < high]
                       for low, high in ((0, 45), (45, 135), (135, 181))]
            print(f"{name}, points at {speed:.2f} m/s: success {np.mean([x['success'] for x in r]):.1%}, "
                  f"reached {np.mean([bool(x['reached']) for x in r]):.1%}, "
                  f"fell {np.mean([not x['survived'] for x in r]):.1%};  "
                  + ", ".join(f"{s} {np.mean(k):.0%}" for s, k in zip(SECTORS, sectors) if k), flush=True)
        for speed in (0.10, 0.20):
            s = straight_test(config, act, args.episodes // 2, speed)
            print(f"{name}, straight 20 s at {speed:.2f} m/s: survival {s['survival']:.0%}, "
                  f"speed {s['speed']:.3f}, alternation {s['alternation']:.0%}, turned {s['turn']:.0f} deg, "
                  f"sideways {s['sideways']:.2f} m", flush=True)


if __name__ == "__main__":
    main()
