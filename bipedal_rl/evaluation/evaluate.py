"""Evaluate a trained policy on episodes it has never seen.

    python -m bipedal_rl.evaluation.evaluate runs/<name>
    python -m bipedal_rl.evaluation.evaluate runs/<name> --checkpoint best --stage balance

The robot is moved only by the chosen controller's actions. The checkpoint is
compared, on identical episodes, with the same network before training and with
controllers that cannot learn.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

TEST_SEED = 10_000         # final reporting
STOOD_SECONDS = 1.0        # standing at least this long at the end of the episode counts as up
VALIDATION_SEED = 20_000   # periodic evaluation during training


def zero_controller(obs, n):
    return np.zeros((len(obs), n))


def random_controller(seed=0):
    rng = np.random.default_rng(seed)
    return lambda obs, n: rng.uniform(-1, 1, (len(obs), n))


def policy_controller(model, noise=False):
    """The network's mean action, optionally with its exploration noise."""
    calls = 0

    def controller(obs, n):
        nonlocal calls
        if noise and model.use_sde and calls % model.sde_sample_freq == 0:
            model.policy.reset_noise(len(obs))   # persistent noise, renewed as in training
        calls += 1
        return model.predict(obs, deterministic=not noise)[0]

    return controller


def frozen_controller(model, config, episodes=5, first_seed=39_900):
    """Holds the average action the policy uses while standing undisturbed.

    Same stance as the policy, but no reactions: if the policy does no better
    than this, it is not using its sensors to balance.
    """
    from .. import runs

    policy, actions = policy_controller(model), []

    def record(obs, n):
        actions.append(policy(obs, n))
        return actions[-1]

    run_episodes(lambda: runs.make_env(config, "stand"), record, episodes, first_seed)
    mean = np.concatenate(actions).mean(axis=0)
    return lambda obs, n: np.tile(mean, (len(obs), 1))


def compare_pairs(policy: list, other: list) -> str:
    """Trials (same seeds) that only one of two controllers survived."""
    policy, other = np.asarray(policy, bool), np.asarray(other, bool)
    return (f"only the policy survived {(policy & ~other).sum()}, "
            f"only the other {(other & ~policy).sum()}")


def run_episodes(make_env, controller, episodes, first_seed=TEST_SEED, batch=10,
                 options=None, gait=False):
    """Run seeded episodes, several robots at a time to share network calls.

    `options` maps an episode index to the options of that episode's reset.
    `gait` adds the step measurements of gait.py to every result.
    """
    from .gait import GaitRecorder

    envs = [make_env() for _ in range(min(batch, episodes))]
    n = envs[0].action_space.shape[0]
    results = []
    for start in range(0, episodes, len(envs)):
        active = []
        for env, seed in zip(envs, range(first_seed + start, first_seed + episodes)):
            obs, info = env.reset(seed=seed,
                                  options=options(seed - first_seed) if options else None)
            active.append([env, obs, {"seed": seed, "command": info["command"], "reward": 0.0,
                                      "steps": 0, "distance": 0.0, "lying": info["lying"]},
                           GaitRecorder(env) if gait else None])
        while active:
            actions = controller(np.stack([item[1] for item in active]), n)
            running = []
            for item, action in zip(active, actions):
                env, _, record, recorder = item
                item[1], reward, terminated, truncated, info = env.step(action)
                record["reward"] += reward
                record["steps"] += 1
                record["distance"] += info.get("velocity", 0.0) * env.dt
                if recorder:
                    recorder.observe(env, info)
                if terminated or truncated:
                    record |= {"survived": truncated, "fall_reason": info["fall_reason"],
                               "pushes": info["pushes"], "reached": info["reached"], "up_time": info["up_time"], "seconds": record["steps"] * env.dt}
                    record["speed"] = record["distance"] / record["seconds"]
                    if recorder and recorder.time:
                        record |= recorder.result()
                    results.append(record)
                else:
                    running.append(item)
            active = running
    return sorted(results, key=lambda r: r["seed"])


def summarize(results) -> dict:
    def mean(key):
        return float(np.mean([r[key] for r in results]))
    pushes = sum(r["pushes"] for r in results)
    # Every push is recovered except the last one before a fall.
    failed = sum(not r["survived"] and r["pushes"] > 0 for r in results)
    return {"episodes": len(results), "recovery": 1 - failed / pushes if pushes else float("nan"), "survival": mean("survived"), "seconds": mean("seconds"),
            "reward": mean("reward"), "reached": float(np.mean([r.get("reached", 0) for r in results])), "stood": float(np.mean([r.get("up_time", 0) >= STOOD_SECONDS for r in results])), "speed": mean("speed"), "command": mean("command"),
            "falls": dict(Counter(r["fall_reason"] for r in results if r["fall_reason"]))}


TABLE_HEADER = ("| Controller | Survived | Pushes recovered | Episode (s) | Reward | Speed (m/s) | Falls |\n"
                "|---|---|---|---|---|---|---|")


def table_row(name, s):
    falls = ", ".join(f"{k} {v}" for k, v in s["falls"].items()) or "none"
    recovery = "-" if np.isnan(s["recovery"]) else f"{s['recovery']:.0%}"
    return (f"| {name} | {s['survival']:.0%} | {recovery} | {s['seconds']:.2f} | {s['reward']:.2f} "
            f"| {s['speed']:+.3f} | {falls} |")


def main():
    from functools import partial

    import torch
    from stable_baselines3 import PPO

    from .. import runs

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", default="latest",
                        help="latest (default), best, untrained or a step number")
    parser.add_argument("--stage", help="evaluate in another stage than the training one")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--noise", action="store_true",
                        help="keep the exploration noise, as during training")
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(0)
    config = runs.load_run(args.run)
    path = runs.find_checkpoint(args.run, args.checkpoint)
    model = PPO.load(path, device="cpu")
    untrained = PPO.load(runs.find_checkpoint(args.run, "untrained"), device="cpu")
    print(f"checkpoint {path}  sha256 {runs.file_hash(path)}  trained for {model.num_timesteps:,} steps")
    print(f"stage {args.stage or config['stage']}, {args.episodes} unseen episodes, "
          f"{'with' if args.noise else 'no'} exploration noise\n")
    print(TABLE_HEADER)
    survived = {}
    for name, controller in (("**trained policy**", policy_controller(model, args.noise)),
                             ("frozen pose", frozen_controller(model, config)),
                             ("untrained network", policy_controller(untrained, args.noise)),
                             ("zero action", zero_controller),
                             ("random action", random_controller())):
        results = run_episodes(partial(runs.make_env, config, args.stage), controller, args.episodes)
        print(table_row(name, summarize(results)), flush=True)
        survived[name] = [r["survived"] for r in results]
    trained = survived.pop("**trained policy**")
    print("\nidentical episodes, trained policy against:")
    for name, other in survived.items():
        print(f"  {name}: {compare_pairs(trained, other)}")


if __name__ == "__main__":
    main()
