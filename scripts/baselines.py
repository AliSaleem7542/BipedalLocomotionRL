"""How far do controllers that have learned nothing get in each stage?

    zero     hold the nominal pose
    random   uniform random actions
A trained policy only counts as having learned if it clearly beats these.
Usage: python scripts/baselines.py [--episodes 100] [--hip-roll]
"""
import argparse

import numpy as np

from bipedal_rl.envs import BipedEnv


def evaluate(env, controller, episodes):
    rng = np.random.default_rng(0)
    survived, seconds, rewards, speeds = [], [], [], []
    for episode in range(episodes):
        env.reset(seed=10_000 + episode)
        total, velocity, done = 0.0, [], False
        while not done:
            action = np.zeros(env.action_space.shape) if controller == "zero" \
                else rng.uniform(-1, 1, env.action_space.shape)
            _, reward, terminated, truncated, info = env.step(action)
            total += reward
            velocity.append(info.get("velocity", 0.0))
            done = terminated or truncated
        survived.append(truncated)
        seconds.append(len(velocity) * env.dt)
        rewards.append(total)
        speeds.append(np.mean(velocity))
    return np.mean(survived), np.mean(seconds), np.mean(rewards), np.mean(speeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--hip-roll", action="store_true")
    args = parser.parse_args()
    print("| Stage | Controller | Survived | Mean time (s) | Mean reward | Mean speed (m/s) |")
    print("|---|---|---|---|---|---|")
    for stage in ("stand", "balance", "first_steps", "walk"):
        env = BipedEnv(stage, hip_roll=args.hip_roll)
        for controller in ("zero", "random"):
            up, seconds, reward, speed = evaluate(env, controller, args.episodes)
            print(f"| {stage} | {controller} | {up:.0%} | {seconds:.2f} | {reward:.2f} | {speed:+.3f} |")


if __name__ == "__main__":
    main()
