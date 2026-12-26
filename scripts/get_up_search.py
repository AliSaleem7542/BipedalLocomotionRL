"""Can the robot physically get up? A search over motor targets, without learning.

    python scripts/get_up_search.py --ways 1
    python scripts/get_up_search.py --ways 24 --processes 4 --save configs/get_up_ways.npz

Each way starts from another random lying position (as in stages/get_up.yaml). The
cross-entropy method chooses 7 sets of joint targets, 0.32 s each. A way found proves that
getting up is possible; finding none is only evidence. No policy ever sees or copies these
movements: the saved file only holds positions along them, where training may start.
"""
import argparse
import time
from multiprocessing import get_context

import mujoco
import numpy as np

from bipedal_rl.envs import BipedEnv
from bipedal_rl.envs.biped_env import UP_HEIGHT, UP_TILT
from bipedal_rl.robot import load_config

SETS, HOLD, REST = 7, 16, 4            # target sets, control periods each, sets of standing after them
POPULATION, ELITE, ROUNDS, RESTARTS = 80, 12, 40, 3


def search(seed, limit=150.0):
    """Positions, velocities and seconds before standing, every 20 ms; or None."""
    env = BipedEnv("get_up", robot_config=load_config(flexible=True))
    env.reset(seed=seed)
    robot, rng = env.robot, np.random.default_rng(seed)
    model, data, n = robot.model, robot.data, robot.num_joints
    start, middle = (data.qpos.copy(), data.qvel.copy()), (robot.joint_low + robot.joint_high) / 2
    half = (robot.joint_high - robot.joint_low) / 2

    def is_up():
        return (robot.tilt < UP_TILT and robot.torso_height > UP_HEIGHT * robot.nominal_height
                and not robot.body_touches_floor())

    def play(x, record=None):
        mujoco.mj_resetData(model, data)
        data.qpos[:], data.qvel[:] = start
        mujoco.mj_forward(model, data)
        best = late = 0.0
        for k in range(SETS + REST):
            robot.set_targets(middle + half * np.clip(x[k], -1, 1) if k < SETS else robot.nominal)
            for i in range(HOLD if record is not None else 4):
                if record is not None:
                    record.append((data.qpos.copy(), data.qvel.copy(), is_up()))
                robot.step(robot.substeps if record is not None else robot.substeps * HOLD // 4)
            score = np.cos(robot.tilt) + robot.torso_height / robot.nominal_height
            best = max(best, score)
            late += score / 2 if k >= SETS + REST - 2 else 0
        return late + 0.3 * best + 2 * is_up(), is_up()

    began = time.time()
    for _ in range(RESTARTS):
        mean, spread, found = np.zeros((SETS, n)), np.full((SETS, n), 0.8), None
        for round_ in range(ROUNDS):
            tries = mean + spread * rng.normal(size=(POPULATION, SETS, n))
            scores = [play(x) for x in tries]
            order = np.argsort([-s for s, _ in scores])[:ELITE]
            mean = 0.2 * mean + 0.8 * tries[order].mean(axis=0)
            spread = 0.2 * spread + 0.8 * tries[order].std(axis=0) + 0.02
            if all(ok for _, ok in (scores[i] for i in order)):      # not just one lucky try
                found = tries[order[0]]
                break
            if time.time() - began > limit:
                return None
        if found is not None:
            record = []
            play(found, record)
            up = np.array([u for *_, u in record])
            if not up[-1]:
                continue
            stands = len(up) - np.argmin(up[::-1]) if not up.all() else 0
            to_go = (stands - np.arange(len(up))) * env.dt
            keep = to_go >= 0
            return (np.array([q for q, *_ in record])[keep], np.array([v for _, v, _ in record])[keep],
                    to_go[keep])
    return None


def _job(seed):
    result = search(seed)
    return seed, result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ways", type=int, default=1, help="lying positions to try")
    parser.add_argument("--first-seed", type=int, default=400_000)
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--save")
    args = parser.parse_args()
    found = []
    with get_context("spawn").Pool(args.processes) as pool:
        for seed, result in pool.imap(_job, range(args.first_seed, args.first_seed + args.ways)):
            print(f"start {seed}: " + (f"stands after {result[2][0]:.1f} s" if result else "no way found"), flush=True)
            if result:
                found.append(result)
    print(f"{len(found)} of {args.ways} found")
    if args.save and found:
        np.savez_compressed(args.save, qpos=np.concatenate([q for q, _, _ in found]).astype(np.float32),
                            qvel=np.concatenate([v for _, v, _ in found]).astype(np.float32),
                            to_go=np.concatenate([t for *_, t in found]).astype(np.float32),
                            way=np.concatenate([np.full(len(t), i) for i, (*_, t) in enumerate(found)]))


if __name__ == "__main__":
    main()
