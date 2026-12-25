"""Which pushes could this robot survive at all?

For each push, a random search (cross-entropy method) that knows the push in
advance looks for one second of joint targets that keeps the robot up. This is a
diagnostic for setting fair training difficulty. It never controls the robot in
training, evaluation or the simulator.

"possible" is proof: a surviving motion was found. "not found" is only evidence,
because the search is not exhaustive.

    python scripts/push_feasibility.py [--hip-roll] [--forces 4 5 6]
"""
import argparse
import math

import mujoco
import numpy as np

from bipedal_rl.envs.config import load_stage
from bipedal_rl.envs.terminations import fall_reason
from bipedal_rl.robot import Biped, load_config

DIRECTIONS = {"forward": 0, "diagonal front": 45, "sideways": 90,
              "diagonal back": 135, "backward": 180}
KNOTS, STEPS_PER_KNOT = 10, 5     # 1 s of targets, a new one every 0.1 s
TOTAL_STEPS = 175                 # 3.5 s, ending with 2.5 s in the nominal pose
PUSH_STEPS = 5                    # 0.1 s
SAMPLES, ELITES, ITERATIONS, RESTARTS = 40, 8, 9, 2


def simulate(robot, start, scale, plan, force):
    """Positive if the robot survives; otherwise higher means it fell later."""
    mujoco.mj_resetData(robot.model, robot.data)
    robot.data.qpos[:], robot.data.qvel[:] = start
    tilt = 0.0
    for k in range(TOTAL_STEPS):
        knot = k // STEPS_PER_KNOT
        action = np.clip(plan[knot], -1, 1) if knot < KNOTS else 0.0
        robot.set_targets(robot.nominal + scale * action)
        robot.set_push((*force, 0) if k < PUSH_STEPS else (0, 0, 0))
        robot.step()
        tilt += robot.tilt / TOTAL_STEPS
        if fall_reason(robot):
            return k / TOTAL_STEPS - 1 - tilt
    return 1 - tilt


def search(robot, start, scale, force, rng):
    """Joint-target plan that survives the push, or None if none was found."""
    shape = (KNOTS, robot.num_joints)
    for _ in range(RESTARTS):
        mean, std = np.zeros(shape), np.full(shape, 0.6)
        for _ in range(ITERATIONS):
            plans = mean + std * rng.standard_normal((SAMPLES, *shape))
            plans[0] = mean
            scores = []
            for plan in plans:
                scores.append(simulate(robot, start, scale, plan, force))
                if scores[-1] > 0:
                    return plan
            elite = plans[np.argsort(scores)[-ELITES:]]
            mean, std = elite.mean(axis=0), 0.8 * elite.std(axis=0) + 0.05
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hip-roll", action="store_true")
    parser.add_argument("--forces", type=float, nargs="+", default=[4, 5, 6])
    args = parser.parse_args()
    robot = Biped(load_config(hip_roll=args.hip_roll))
    scales = load_stage("balance")["action_scale"]
    scale = np.array([scales[name.split("_", 1)[1]] for name in robot.joint_names])
    robot.step(250)   # settle
    start = robot.data.qpos.copy(), robot.data.qvel.copy()

    print(f"{robot.num_joints} joints, 0.1 s pushes\n")
    print("| Push | " + " | ".join(DIRECTIONS) + " |")
    print("|---" * (len(DIRECTIONS) + 1) + "|")
    for force in args.forces:
        cells = []
        for degrees in DIRECTIONS.values():
            angle = math.radians(degrees)
            vector = force * math.cos(angle), force * math.sin(angle)
            found = search(robot, start, scale, vector, np.random.default_rng(0))
            cells.append("possible" if found is not None else "not found")
        print(f"| {force:g} N | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
