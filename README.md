# Bipedal RL

A small biped that learns to balance and walk with reinforcement learning (PPO) in MuJoCo.
See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the design and roadmap.

**Status:** M2, the robot model and Gymnasium environment are built and tested. No policy has been trained yet.
The robot stands because its motors hold a pose, not because it has learned to balance.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e '.[train,dev]'
```

`requirements.lock` records the exact versions used.

## Use

```bash
.venv/bin/python scripts/view_robot.py                # hold the pose; arrow keys push, Enter resets
.venv/bin/python scripts/view_robot.py --mode sweep   # move each joint in turn
.venv/bin/python scripts/view_robot.py --mode limp    # motors off
.venv/bin/python scripts/physics_report.py            # stability measurements
.venv/bin/python scripts/baselines.py                 # results without any learning
.venv/bin/python scripts/benchmark.py                 # speed and memory
.venv/bin/pytest                                      # all tests
```

Robot dimensions, motors, colours and the `hip_roll` / `planar` switches are in `configs/robot.yaml`.
Reward weights, commands, pushes and episode length are in `configs/env.yaml`, with per-stage changes in `configs/stages/`.
The observation and action layout is documented at the top of `bipedal_rl/envs/biped_env.py`.
