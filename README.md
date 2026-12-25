# Bipedal RL

A small biped that learns to balance and walk with reinforcement learning (PPO) in MuJoCo.
See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the design and roadmap.

**Status:** M4 in progress. The balance policy reacts to pushes, but is not yet established as better than holding still.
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

### Train and evaluate

```bash
.venv/bin/python -m bipedal_rl.training.train --stage balance --steps 1000000 --name balance_1
.venv/bin/python -m bipedal_rl.training.train --resume runs/balance_1 --steps 1000000
.venv/bin/python -m bipedal_rl.evaluation.evaluate runs/balance_1
.venv/bin/python -m bipedal_rl.evaluation.evaluate runs/balance_1 --checkpoint best --noise
.venv/bin/python -m bipedal_rl.evaluation.push_test runs/balance_1   # controlled pushes
.venv/bin/python -m bipedal_rl.evaluation.plots runs/balance_1       # learning curves
.venv/bin/python scripts/push_feasibility.py                         # which pushes are survivable
.venv/bin/python scripts/diagnose_balance.py runs/balance_1          # why strong pushes fail
.venv/bin/tensorboard --logdir runs
```

Stages: `stand`, `balance`, `first_steps`, `walk`. Ctrl+C saves before stopping.
PPO settings are in `configs/ppo.yaml`. Each run folder keeps its own copy of all settings.

Robot dimensions, motors, colours and the `hip_roll` / `planar` switches are in `configs/robot.yaml`.
Reward weights, commands, pushes and episode length are in `configs/env.yaml`, with per-stage changes in `configs/stages/`.
The observation and action layout is documented at the top of `bipedal_rl/envs/biped_env.py`.
