"""Measure the robot's physical behaviour with NO policy (nominal pose held).

The push limits below are the passive baseline that a learned balance policy
must beat. Usage: python scripts/physics_report.py [--hip-roll | --planar]
"""
import argparse
import math
import time

from bipedal_rl.envs.terminations import fall_reason
from bipedal_rl.robot import Biped, load_config


def survives(robot, force, direction, seconds=4.0, push_time=0.1):
    robot.reset()
    robot.step(125)   # settle for 0.5 s
    push_steps = round(push_time / 0.02)
    for k in range(round(seconds / 0.02)):
        on = k < push_steps
        robot.set_push([force * direction[0] * on, force * direction[1] * on, 0])
        robot.step()
        if fall_reason(robot):
            return False
    return True


def push_limit(robot, direction, resolution=0.05):
    """Largest force found, by bisection, that the passive robot survives."""
    low, high = 0.0, 20.0
    while high - low > resolution:
        mid = (low + high) / 2
        low, high = (mid, high) if survives(robot, mid, direction) else (low, mid)
    return low


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--hip-roll", action="store_true")
    variant.add_argument("--planar", action="store_true")
    args = parser.parse_args()
    robot = Biped(load_config(hip_roll=args.hip_roll, planar=args.planar))

    print(f"joints {robot.num_joints}   mass {robot.total_mass:.3f} kg   "
          f"torso height {robot.nominal_height:.4f} m")
    robot.step(2500)
    left, right = robot.foot_forces()
    print(f"after 10 s, no policy: fallen={fall_reason(robot)}  "
          f"tilt={math.degrees(robot.tilt):.2f} deg  sag="
          f"{1000 * (robot.nominal_height - robot.torso_height):.2f} mm  "
          f"peak torque={abs(robot.torques).max():.3f} N*m")
    print(f"foot forces: left {left:.3f} N, right {right:.3f} N, "
          f"weight {robot.total_mass * 9.81:.3f} N")

    directions = {"forward": (1, 0), "backward": (-1, 0)}
    if not args.planar:
        directions |= {"left": (0, 1), "right": (0, -1)}
    print("passive push limits (0.1 s push):")
    for name, direction in directions.items():
        force = push_limit(robot, direction)
        print(f"  {name:9s}{force:5.2f} N  ({force * 0.1:.3f} N*s)")

    robot.reset()
    start = time.perf_counter()
    robot.step(50_000)
    rate = 50_000 / (time.perf_counter() - start)
    print(f"raw physics speed while standing: {rate:,.0f} steps/s on one core")


if __name__ == "__main__":
    main()
