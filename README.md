# Bipedal RL

A small biped that learns to balance and walk with reinforcement learning (PPO) in MuJoCo.
See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the design and roadmap.
[docs/PROJECT_GUIDE.pdf](docs/PROJECT_GUIDE.pdf) explains the folders, the code and the algorithms.

**Status:** M7, results prepared for the report. The robot also learned to steer: it walks to a clicked point (0.5 to 1 m away, any direction) in 77% of 200 tests at 0.10 m/s and 93% at 0.15 m/s; before that training 4.5% and 3.5% (one seed). Using the network in the mirror for right turns (a fixed rule, not learned) raises this to 95% and 98% on new points. A policy trained for 1.3 M steps balances and takes recovery steps: the best of three training seeds survives 96.5% of test episodes with 1-4 N pushes, against 59% for holding still. The mean of the three seeds is 83% (96.5%, 81%, 70.5%), and only the best one recovers strong forward pushes. Walking, from three clean training seeds: all three walk at 0.10 m/s (99.8% survival, 93% alternating steps on average); without learning to balance first, none of three did (with the same number of walking steps), but only one meets the criteria at 0.20 m/s, and their balance falls to 63%, no better than holding still. Another 500k steps on the hardest level did not change this. The best walker came from five 500k-step trials tuned on one seed: it survives all of 100 unseen 20 s walks at a commanded 0.20 m/s with 98% alternating steps, and 91% of balance episodes with 1-4 N pushes. It does not keep its direction: at 0.20 m/s it walks in a half circle.

Standing still on a flat floor needs no learning: the motors hold a pose. That is why every result is compared with holding still.

## Run the simulator on your computer

You need Linux, Python 3.12 or newer, Git and about 1.5 GB of free space. No graphics card is needed for the physics or the network.
The trained networks are included.

**1. Download and install (once)**

```bash
git clone https://github.com/AliSaleem7542/BipedalLocomotionRL.git
cd BipedalLocomotionRL
python3 -m venv .venv
.venv/bin/pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e '.[train,sim]'
```

If `python3 -m venv` fails on Ubuntu or Pop!_OS, run `sudo apt install python3-venv` first.

**2. Start it**

```bash
.venv/bin/python -m bipedal_rl.simulator
```

**3. Open http://localhost:8000 in a browser.** Press **G** for the guided demo, **S** for the side-by-side comparison, or click the
floor to make the robot walk there. **Ctrl+C** in the terminal stops the simulator.

Windows and macOS are untested. On Windows, try WSL (Linux inside Windows).

## Setup for development

As above, but also install the test tools:

```bash
.venv/bin/pip install -e '.[train,sim,dev]'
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

### Live 3D simulator

```bash
.venv/bin/python -m bipedal_rl.simulator      # then open http://localhost:8000
```

Python runs the physics and the trained policy in real time; the browser only draws. Choose who controls
the robot, set the walking speed, push it, pause or slow it down. The page names the checkpoint file and hash in use.
Click the floor and the robot walks there; Shift + click puts the football there; "Chase ball" makes the ball its goal. "Physics view" shows the simple shapes that are really simulated.
"Side by side" shows the untrained, balancing and walking policies with the same start under the same push.
"Play against the robot": two robots in one world; whoever kicks the ball first gets the point, and the ball rolls on by physics. You choose where yours walks, the same trained network walks both.
"Guided demo" plays a 74 s tour (hello, two pushes, walking, ball, speech); its timeline is in `configs/simulator.yaml`.
`scripts/side_by_side.py` measures how often each robot stays up (about 3 min, no training).
Keys: arrows push, Space pauses, R new start, F follow, O objects, C chase ball, V voice, P physics view, S side by side, M match, G guided demo, Esc stops it, 1-5 choose the controller. Which checkpoints are offered is
set in `configs/simulator.yaml`; they must exist in `runs/`. Only this computer can open the page, and it needs no internet.

### Figures and tables for the report

```bash
.venv/bin/python scripts/report_data.py      # repeats the headline tests, no training, about 25 min
.venv/bin/python scripts/report_figures.py   # then open report/RESULTS.html
```

### Train and evaluate

```bash
.venv/bin/python -m bipedal_rl.training.train --stage balance --steps 1000000 --name balance_1
.venv/bin/python -m bipedal_rl.training.train --resume runs/balance_1 --steps 1000000
.venv/bin/python -m bipedal_rl.evaluation.evaluate runs/balance_1
.venv/bin/python -m bipedal_rl.evaluation.evaluate runs/balance_1 --checkpoint best --noise
.venv/bin/python -m bipedal_rl.evaluation.point_test runs/steer_1    # walking to points
.venv/bin/python -m bipedal_rl.evaluation.push_test runs/balance_1   # controlled pushes
.venv/bin/python -m bipedal_rl.evaluation.compare runs/a runs/b --episodes 400   # several runs
.venv/bin/python -m bipedal_rl.evaluation.plots runs/balance_1       # learning curves
.venv/bin/python scripts/push_feasibility.py                         # which pushes are survivable
.venv/bin/python scripts/diagnose_balance.py runs/balance_1          # why strong pushes fail
.venv/bin/tensorboard --logdir runs
```

Add `--sde` when training for exploration noise that persists for 0.1 s.
Stages: `stand`, `balance`, `balance_capture`, `first_steps`, `walk`. Ctrl+C saves before stopping.
Training pauses when the CPU overheats or throttles and stops if that persists (`guard` in `configs/ppo.yaml`).
To continue a run without touching the original: `--resume runs/a --copy-to b --steps 1000000 --patience 400000`.
PPO settings are in `configs/ppo.yaml`. Each run folder keeps its own copy of all settings.

Robot dimensions, motors, colours and the `hip_roll` / `planar` switches are in `configs/robot.yaml`.
Reward weights, commands, pushes and episode length are in `configs/env.yaml`, with per-stage changes in `configs/stages/`.
The observation and action layout is documented at the top of `bipedal_rl/envs/biped_env.py`.


We have a limitation of harware but in future we will try to implement it on real hardware