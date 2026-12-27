"""How often does each robot of the side-by-side comparison stay up? No training.

    python scripts/side_by_side.py [--rounds 50] [--processes 3]

Plays the simulator's own rounds, for pushes from four sides, and writes
report/data/side_by_side.csv. The page shows these numbers beside the live robots.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from bipedal_rl.simulator.simulation import DIRECTIONS

OUT = Path(__file__).parents[1] / "report" / "data" / "side_by_side.csv"
FORCES = [2.0, 3.0, 4.0]
FIRST_SEED = 400_000           # not used by any training or other test


def prepare():
    """Once per process: load the policies."""
    import torch
    from bipedal_rl.simulator.server import build

    global server
    torch.set_num_threads(1)
    server = build()


def play(direction, force, rounds):
    comparison, about = server.comparison, {p["id"]: p for p in server.setup["policies"]}
    comparison.clear()
    comparison.seed = FIRST_SEED
    for _ in range(rounds):
        comparison.push(direction, force)
        while not comparison.over:
            comparison.step()
    return [[direction, force, name, about[name]["hash"], rounds, up]
            for name, up in comparison.stayed_up.items()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--processes", type=int, default=3)
    args = parser.parse_args()
    conditions = [(d, f, args.rounds) for d in DIRECTIONS for f in FORCES]
    with ProcessPoolExecutor(args.processes, initializer=prepare) as pool:
        rows = [r for part in pool.map(play, *zip(*conditions)) for r in part]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        csv.writer(f).writerows([["direction", "force", "robot", "hash", "rounds", "stayed_up"], *rows])
    for r in rows:
        print(*r)
