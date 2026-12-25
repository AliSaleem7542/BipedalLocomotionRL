"""How far do controllers that have learned nothing get in each stage?

    zero     hold the nominal pose
    random   uniform random actions
A trained policy only counts as having learned if it clearly beats these.
Usage: python scripts/baselines.py [--episodes 100] [--hip-roll]
"""
import argparse
from functools import partial

from bipedal_rl.envs import BipedEnv
from bipedal_rl.evaluation.evaluate import (
    TABLE_HEADER, random_controller, run_episodes, summarize, table_row, zero_controller)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--hip-roll", action="store_true")
    args = parser.parse_args()
    print(TABLE_HEADER)
    for stage in ("stand", "balance", "first_steps", "walk"):
        env = partial(BipedEnv, stage, hip_roll=args.hip_roll)
        for name, controller in (("zero", zero_controller), ("random", random_controller())):
            summary = summarize(run_episodes(env, controller, args.episodes))
            print(table_row(f"{stage}: {name}", summary), flush=True)


if __name__ == "__main__":
    main()
