"""Full walking test: movement, stepping, falls, recovery and retained balance.

    python -m bipedal_rl.evaluation.walk_test runs/<name> [--checkpoint best]

Every controller gets identical unseen episodes without exploration noise:

    trained policy    the chosen checkpoint
    starting policy   the same network before this run (step 0)
    standing still    zero action, the nominal pose

The pass marks are those of stage S2 in PROJECT_PLAN.md, Section 7.3, with
"both feet alternate" made precise.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import runs
from .evaluate import TEST_SEED, policy_controller, run_episodes, summarize, zero_controller
from .gait import summarize_gait
from .push_test import DIRECTIONS, push_test

PASS = {"survival": 0.8, "walk_speed": 0.05, "steps_per_10s": 5, "alternation": 0.8}
COMMANDS = (0.0, 0.05, 0.10, 0.15, 0.20)
FORCES = (1.0, 2.0, 3.0)
STARTS = 5
PUSH_SEED = 45_000   # not the pushes used for validation during training


def _job(folder, checkpoint, part, episodes):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    config = runs.load_run(folder)
    controller = (zero_controller if checkpoint is None else
                  policy_controller(PPO.load(runs.find_checkpoint(folder, checkpoint), device="cpu")))
    if part == "pushes":
        speed = config["env"]["command"]["speed"][1]
        return push_test(config, {"it": controller}, FORCES, STARTS, first_seed=PUSH_SEED,
                         command=speed)["it"].tolist()
    if part == "balance":
        results = run_episodes(lambda: runs.make_env(config, "balance"), controller, episodes)
        return [r["survived"] for r in results]
    if part == "commands":
        out = {}
        for command in COMMANDS:
            results = run_episodes(lambda: runs.make_env(config), controller, episodes // 5,
                                   TEST_SEED + 5_000, options=lambda i: {"command": command})
            out[command] = summarize(results) | summarize_gait(results)
        return out
    return run_episodes(lambda: runs.make_env(config), controller, episodes, gait=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--processes", type=int, default=3)
    args = parser.parse_args()

    controllers = {"trained policy": args.checkpoint, "starting policy": "untrained",
                   "standing still": None}
    parts = ("walk", "commands", "pushes", "balance")
    with ProcessPoolExecutor(args.processes) as pool:
        jobs = {(name, part): pool.submit(_job, args.run, checkpoint, part, args.episodes)
                for part in parts for name, checkpoint in controllers.items()
                if not (part == "commands" and name != "trained policy")}
        done = {key: job.result() for key, job in jobs.items()}

    path = runs.find_checkpoint(args.run, args.checkpoint)
    print(f"checkpoint {path}  sha256 {runs.file_hash(path)}\n")
    walk = {n: summarize(done[n, "walk"]) | summarize_gait(done[n, "walk"]) for n in controllers}
    print(f"Walking at the commanded speed, {args.episodes} unseen episodes\n")
    print("| Measure | " + " | ".join(controllers) + " |\n" + "|---" * (len(controllers) + 1) + "|")
    for label, key, form in (
            ("Survived", "survival", ".1%"), ("Episode (s)", "seconds", ".2f"),
            ("Speed (m/s)", "walk_speed", "+.3f"), ("Commanded (m/s)", "command", ".2f"),
            ("Distance forward (m)", "net_forward", "+.2f"), ("Drift sideways (m)", "sideways", ".2f"),
            ("Turned (degrees)", "turn", ".0f"), ("Forward steps per 10 s", "steps_per_10s", ".1f"),
            ("Foot lifts per 10 s", "swings_per_10s", ".1f"), ("Steps that alternate", "alternation", ".0%"),
            ("Step length (cm)", "step_length", ".3f"), ("Feet slid (m)", "slip", ".2f"),
            ("Left/right stance difference", "stance_difference", ".0%"),
            ("Mean tilt (degrees)", "tilt", ".1f"), ("Reward", "reward", ".2f")):
        scale = 100 if "(cm)" in label else 1
        form = ".1f" if scale == 100 else form
        print(f"| {label} | " + " | ".join(format(w[key] * scale, form) for w in walk.values()) + " |")
    print("| Falls | " + " | ".join(
        ", ".join(f"{k} {v}" for k, v in w["falls"].items()) or "none" for w in walk.values()) + " |")

    trained = walk["trained policy"]
    print("\nS2 pass marks:")
    for key, mark in PASS.items():
        print(f"  {key} {trained[key]:.2f} >= {mark}: {'PASS' if trained[key] >= mark else 'FAIL'}")

    print("\n| Commanded (m/s) | Speed (m/s) | Survived |\n|---|---|---|")
    for command, s in done["trained policy", "commands"].items():
        print(f"| {command:.2f} | {s['speed']:+.3f} | {s['survival']:.0%} |")

    shape = (len(FORCES), len(DIRECTIONS), STARTS)
    print("\nPushed while told to walk: recovered\n")
    print("| Controller | all | " + " | ".join(f"{f:g} N" for f in FORCES) + " | "
          + " | ".join(DIRECTIONS) + " |\n" + "|---" * (2 + len(FORCES) + len(DIRECTIONS)) + "|")
    for name in controllers:
        ok = np.reshape(done[name, "pushes"], shape)
        cells = [ok.mean(), *ok.mean(axis=(1, 2)), *ok.mean(axis=(0, 2))]
        print(f"| {name} | " + " | ".join(f"{c:.0%}" for c in cells) + " |")

    print(f"\nBalance task (command 0, 1-4 N pushes), {args.episodes} episodes: survived")
    for name in controllers:
        print(f"  {name}: {np.mean(done[name, 'balance']):.1%}")

    output = args.run / f"walk_test_{args.checkpoint}.json"
    output.write_text(json.dumps({f"{n}/{p}": v for (n, p), v in done.items()}))
    print("saved", output)


if __name__ == "__main__":
    main()
