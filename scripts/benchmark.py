"""Measure environment speed and memory for 1, 2 and 4 environments.

No training happens. Two workloads are timed with each layout:
  env       environments driven by small random actions
  rollout   the same, with actions from an UNTRAINED 2x128 policy network, which
            is what PPO does while collecting data

Every measurement runs in a fresh process, one at a time, and layouts are
interleaved between repeats so that laptop heating affects them equally.
Close other programs first. Usage: python scripts/benchmark.py
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

LAYOUTS = [("sequential", 1, 6), ("sequential", 2, 6), ("sequential", 4, 6),
           ("parallel", 2, 6), ("parallel", 4, 6), ("sequential", 1, 8)]


def make_env(hip_roll):
    from bipedal_rl.envs import BipedEnv
    return BipedEnv("walk", hip_roll=hip_roll)


def measure(layout, count, joints, seconds):
    """Runs in the child process; prints one JSON line."""
    from functools import partial

    import numpy as np
    import psutil
    import torch
    from stable_baselines3.common.policies import ActorCriticPolicy
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    torch.set_num_threads(1)
    vec_class = SubprocVecEnv if layout == "parallel" else DummyVecEnv
    vec = vec_class([partial(make_env, joints == 8)] * count)
    vec.seed(0)
    obs = vec.reset()
    policy = ActorCriticPolicy(vec.observation_space, vec.action_space, lambda _: 3e-4,
                               net_arch={"pi": [128, 128], "vf": [128, 128]}, log_std_init=-1.0)
    rng = np.random.default_rng(0)
    shape = (count, joints)

    def random_actions(_):
        return rng.uniform(-0.3, 0.3, shape).astype(np.float32)

    def policy_actions(obs):
        with torch.no_grad():
            actions, _, _ = policy(torch.as_tensor(obs))
        return np.clip(actions.numpy(), -1, 1)

    result = {}
    for name, choose in (("env", random_actions), ("rollout", policy_actions)):
        for _ in range(200):   # warm up
            obs = vec.step(choose(obs))[0]
        steps, start = 0, time.perf_counter()
        while time.perf_counter() - start < seconds:
            for _ in range(50):
                obs = vec.step(choose(obs))[0]
            steps += 50 * count
        result[name] = steps / (time.perf_counter() - start)
    main = psutil.Process()
    # PSS divides shared pages among their users, so it can be summed fairly.
    result["memory"] = sum(p.memory_full_info().pss
                           for p in [main, *main.children(recursive=True)]) / 2**20
    vec.close()
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=1.0, help="per workload and repeat")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        layout, count, joints = args.child.split(",")
        return measure(layout, int(count), int(joints), args.seconds)

    import psutil
    env = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    results = {key: [] for key in LAYOUTS}
    for _ in range(args.repeats):
        for key in LAYOUTS:
            command = [sys.executable, __file__, "--child", ",".join(map(str, key)),
                       "--seconds", str(args.seconds)]
            out = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
            results[key].append(json.loads(out.stdout.splitlines()[-1]))

    free = psutil.virtual_memory().available / 2**20
    print(f"median of {args.repeats} runs (min-max); available RAM afterwards {free:.0f} MiB\n")
    print("| Joints | Layout | Envs | env steps/s | rollout steps/s | Memory (MiB) |")
    print("|---|---|---|---|---|---|")
    for (layout, count, joints), runs in results.items():
        def cell(name):
            values = [r[name] for r in runs]
            return f"{statistics.median(values):,.0f} ({min(values):,.0f}-{max(values):,.0f})"
        print(f"| {joints} | {layout} | {count} | {cell('env')} | {cell('rollout')} "
              f"| {statistics.median(r['memory'] for r in runs):,.0f} |")


if __name__ == "__main__":
    main()
