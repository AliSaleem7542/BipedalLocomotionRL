"""Why does a balance policy fail on strong forward and backward pushes?

    python scripts/diagnose_balance.py runs/<name>

1. Exploration: how often does the policy plus its training noise recover by
   chance? PPO can only reinforce recoveries that it sometimes experiences.
   "held" noise keeps each random value for 0.1 s instead of 0.02 s.
2. Anatomy: what a successful recovery (found by the search in
   push_feasibility.py) looks like next to the policy's attempt, and whether the
   reward pays for it.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from push_feasibility import KNOTS, STEPS_PER_KNOT, search
from stable_baselines3 import PPO

from bipedal_rl import runs
from bipedal_rl.envs import BipedEnv
from bipedal_rl.envs.config import load_stage, merge
from bipedal_rl.evaluation.evaluate import policy_controller, run_episodes, zero_controller

PUSH_STEP = 50   # 1 s after the start
DIRECTIONS = {"forward": 0.0, "backward": math.pi}


def push(force, angle):
    return {"push": {"force": (force * math.cos(angle), force * math.sin(angle)),
                     "time": PUSH_STEP * 0.02}}


def noisy_controller(mean, std, hold):
    """Policy plus noise redrawn every `hold` steps. For one robot at a time."""
    rng, state = np.random.default_rng(0), {"step": 0}

    def controller(obs, n):
        if state["step"] % hold == 0:
            state["noise"] = rng.standard_normal((len(obs), n)) * std
        state["step"] += 1
        return np.clip(mean(obs, n) + state["noise"], -1, 1)

    return controller


def recovery_rate(make_env, controller, force, angle, trials):
    results = run_episodes(make_env, controller, trials, 90_000, batch=1,
                           options=lambda _: push(force, angle))
    return np.mean([r["survived"] for r in results])


def describe(env, controller, force, angle):
    """One noise-free trial from the nominal pose."""
    env.reset(seed=0, options=push(force, angle))
    env.robot.reset()
    obs, step, done = env._observe(), 0, False
    airborne, rewards = np.zeros(2), []
    while not done:
        if step == PUSH_STEP:
            start = [env.robot.data.body(f"{s}_foot").xpos[0] for s in ("left", "right")]
        obs, reward, terminated, truncated, _ = env.step(controller(obs, step))
        if step >= PUSH_STEP:
            airborne += ~env._contact
            rewards.append(reward)
        step, done = step + 1, terminated or truncated
    end = [env.robot.data.body(f"{s}_foot").xpos[0] for s in ("left", "right")]
    value = sum(r * 0.99 ** i for i, r in enumerate(rewards))
    shift = 100 * (np.array(end) - start)
    return (f"{'recovered' if truncated else 'fell':9s}  feet in the air {airborne[0] * env.dt:.2f} / "
            f"{airborne[1] * env.dt:.2f} s  feet moved {shift[0]:+.0f} / {shift[1]:+.0f} cm  "
            f"discounted reward {value:+.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", default="latest")
    parser.add_argument("--trials", type=int, default=80)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = runs.load_run(args.run)
    model = PPO.load(runs.find_checkpoint(args.run, args.checkpoint), device="cpu")
    policy = policy_controller(model)
    settings = merge(load_stage("stand"), {"episode_seconds": 5.0})

    def make_env():
        return BipedEnv(config=settings, robot_config=config["robot"])

    print(f"1. Chance of recovery with training noise ({args.trials} trials)\n")
    print("| Push | no noise | training noise | held noise |\n|---|---|---|---|")
    for name, angle in DIRECTIONS.items():
        for force in (3.0, 3.5, 4.0):
            rates = [recovery_rate(make_env, policy, force, angle, 10)]
            torch.manual_seed(0)
            rates.append(recovery_rate(make_env, policy_controller(model, noise=True), force, angle,
                                       args.trials))
            if not model.use_sde:   # state-dependent noise is already held
                std = model.policy.log_std.detach().exp().numpy()
                rates.append(recovery_rate(make_env, noisy_controller(policy, std, 5), force, angle,
                                           args.trials))
            print(f"| {name} {force:g} N | " + " | ".join(f"{r:.0%}" for r in rates)
                  + (" | - |" if model.use_sde else " |"), flush=True)

    print("\n2. Anatomy of a recovery\n")
    env = make_env()
    n = env.robot.num_joints
    for name, angle in DIRECTIONS.items():
        for force in (3.5, 4.0):
            env.reset(seed=0)
            env.robot.reset()
            env.robot.step(PUSH_STEP * env.robot.substeps)
            start = env.robot.data.qpos.copy(), env.robot.data.qvel.copy()
            plan = search(env.robot, start, env._action_scale,
                          (force * math.cos(angle), force * math.sin(angle)),
                          np.random.default_rng(0))
            print(f"{name} {force:g} N")
            if plan is not None:
                def planned(_, step):
                    knot = (step - PUSH_STEP) // STEPS_PER_KNOT
                    return plan[knot] if 0 <= knot < KNOTS else np.zeros(n)
                print("  search       ", describe(env, planned, force, angle))
            print("  policy       ", describe(env, lambda o, _: policy(o[None], n)[0], force, angle))
            print("  holding still", describe(env, lambda o, _: zero_controller(o[None], n)[0],
                                              force, angle), flush=True)


if __name__ == "__main__":
    main()
