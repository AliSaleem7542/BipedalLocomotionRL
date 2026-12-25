"""Look closely at a walking policy: footfalls, sliding, pictures and what the reward pays.

    python scripts/gait_report.py runs/<name> [--checkpoint best]

Saves footfalls.png and film_strip.png in the run folder. No exploration noise.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bipedal_rl import runs
from bipedal_rl.evaluation.evaluate import TEST_SEED
from bipedal_rl.evaluation.gait import GaitRecorder

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("run", type=Path)
parser.add_argument("--checkpoint", default="best")
parser.add_argument("--episodes", type=int, default=20)
args = parser.parse_args()

torch.set_num_threads(1)
config = runs.load_run(args.run)
model = PPO.load(runs.find_checkpoint(args.run, args.checkpoint), device="cpu")
env = runs.make_env(config)
renderer = mujoco.Renderer(env.robot.model, 240, 240)
camera = mujoco.MjvCamera()
camera.distance, camera.azimuth, camera.elevation = 0.55, 90, -8

travel, sliding, seconds, rewards, order, frames = np.zeros(2), np.zeros(2), 0.0, {}, "", []
for episode in range(args.episodes):
    obs, _ = env.reset(seed=TEST_SEED + episode)
    gait, contacts, done = GaitRecorder(env), [], False
    while not done:
        before = gait.positions
        obs, _, fell, ended, info = env.step(model.predict(obs, deterministic=True)[0])
        done = fell or ended
        gait.observe(env, info)
        moved = (gait.positions - before) @ gait.end_heading   # it may turn while walking
        contacts.append(info["foot_contact"])
        travel += moved
        sliding += moved * info["foot_contact"]
        for name, value in info["reward_terms"].items():
            rewards[name] = rewards.get(name, 0.0) + value
        if episode == 0 and 100 < len(contacts) <= 148 and len(contacts) % 4 == 0:
            camera.lookat[:] = env.robot.torso_pos - [0, 0, 0.05]
            renderer.update_scene(env.robot.data, camera)
            frames.append(renderer.render())
    seconds += len(contacts) * env.dt
    if episode == 0:
        first, order = np.array(contacts), "".join("LR"[foot] for foot, _ in gait.steps)

for i, side in enumerate(("left", "right")):
    print(f"{side} foot: moved {travel[i] / args.episodes:.2f} m forward per episode, "
          f"{sliding[i] / travel[i]:.0%} of it while touching the floor")
print(f"both feet: {sliding.sum() / travel.sum():.0%} of the movement was sliding")
print("forward steps in the first episode:", order)
print("reward per second:", {k: round(v / seconds, 3) for k, v in rewards.items()})

time = np.arange(len(first)) * env.dt
part = (time >= 2) & (time < 6)
fig, ax = plt.subplots(figsize=(12, 1.9))
for i, color in enumerate(("#257de0", "#f47230")):
    ax.fill_between(time[part], 1.1 - i, 1.9 - i, where=first[part, i], step="post", color=color)
ax.set_yticks([1.5, 0.5], ["left foot", "right foot"])
ax.set_xlabel("time (s); coloured = on the floor")
ax.spines[:].set_visible(False)
fig.tight_layout()
fig.savefig(args.run / "footfalls.png", dpi=110)
plt.imsave(args.run / "film_strip.png", np.vstack([np.hstack(frames[:6]), np.hstack(frames[6:12])]))
print("saved", args.run / "footfalls.png", args.run / "film_strip.png")
