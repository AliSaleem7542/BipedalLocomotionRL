# Learning Bipedal Locomotion Through Reinforcement Learning in a 3D Simulation

**Status:** approved 2026-12-25 with the adjustments below. M0 to M3 complete; M4: all 3 training seeds beat holding still, but only 1 of 3 meets the full pass criterion (Section 7.9). M5 in progress: the first 500k-step trial learned to move forward by stepping, but with an irregular, sliding gait; 3 of 4 pass marks met (Section 7.11). The second trial met all four at 0.10 m/s, but the robot veers left and falls at higher speeds (Section 7.13). The third walks nearly straight with 98% alternating steps up to 0.15 m/s, but lost part of the standing balance (Section 7.15). The fourth meets the walking criteria of Section 9 at 0.20 m/s, but still falls to backward pushes while standing (Section 7.17). The fifth meets every target set, including standing balance, but walks in a half circle at 0.20 m/s (Section 7.19). With the method frozen, all three new seeds learned to walk at 0.10 m/s, but only 1 of 3 meets the walking criteria at 0.20 m/s and none keeps the balance target (Section 7.21). 500k more steps on the hardest level did not change that (Section 7.23). M6: first version of the simulator complete, showing trial 5's policy (Section 8.1). A first steering trial lets the robot walk to a clicked point (Section 8.5).
**Date:** 2026-12-25

Numbers marked *(est.)* are engineering estimates to be replaced by measurements at the milestone shown. Everything else was measured on this machine or read from the cited source.

**Approved adjustments**

1. Training starts with **1 environment**. 2 or 4 are used only if the M2 benchmark shows a benefit within the RAM limit.
2. The robot starts with 6 actuated joints (hip, knee, ankle pitch per leg).
3. Hip roll can be enabled later by configuration, without rewriting the environment.
4. Physical stability, joint control, contact, gravity and fall detection are verified before any learning.
5. Standing is never presented as evidence of learning. Balance recovery and forward locomotion are evaluated separately.
6. All Python packages live in the project's `.venv`.
7. Each successful milestone gets a Git commit.
8. The robot stays simple, visually clean and easy to customise.

---

## 1. Summary

We build a ~0.8 kg, ~25 cm biped in MuJoCo, wrap it in a Gymnasium environment, and train a small neural network with PPO, first to balance, then to walk. A dark-themed Three.js page shows the robot live, driven by the same physics and the trained network.

Main design decisions:

| Decision | Choice | Reason |
|---|---|---|
| Physics | MuJoCo, 250 Hz physics, 50 Hz control | Fast on CPU; 50 Hz matches Microduck |
| Action | Target joint angles into a PD motor model | Learns far faster than raw torque |
| Policy | MLP, 2 × 128 units | Cheap on CPU, enough for this task |
| Parallelism | 4 environments in one process (M2 benchmark) | 75% faster than 1 for 9 MiB more; worker processes were slower |
| Simulator UI | Python runs physics and policy; browser only draws | One physics implementation, so the demo cannot differ from training |
| Frontend tooling | Plain JavaScript modules, no build step | Node.js is not installed and not needed |

**One decision needs your input: lateral balance (Section 4.2).** With only hip, knee and ankle *pitch* joints, the robot has no direct way to control sideways tipping.

---

## 2. Inspection results

| Item | Found | Consequence |
|---|---|---|
| Project directory | Empty Git repo, branch `main`, no commits | Clean start |
| Python | 3.12.3, `venv` and `pip` work | Compatible with every library below |
| System Python packages | NumPy 2.5.2, Matplotlib 3.11.1; no MuJoCo, Gymnasium, SB3 or PyTorch | Use an isolated `.venv` |
| Git | 2.43.0 | OK |
| Node.js, ffmpeg | Not found | No JS build step; video export is optional |
| CPU | i7-1355U: 2 performance cores (4 threads) + 8 efficiency cores | Cores are unequal; 12 workers will not be 12× faster |
| CPU governor | `powersave` / `balance_performance` | Try the performance profile for training |
| RAM | 7.3 GiB total, **3.7 GiB available** with Chrome open | RAM is a real limit; close Chrome to train |
| Swap | 7.3 GiB zram + 8 GiB disk | Prevents crashes, but swapping ruins training speed |
| Disk | 73 GiB free | Ample |

Current releases (PyPI, today): `mujoco` 4.2.0, `gymnasium` 1.4.0, `stable-baselines3` 2.9.2, `torch` 2.16.0. SB3 2.9.2 declares support for `gymnasium<2.0`, `numpy<3.0` and `torch>=2.8,<3.0`, so these versions are compatible on paper. A CPU-only PyTorch 2.16.0 build exists for Python 3.12. Installing that build avoids downloading unused CUDA libraries.

---

## 3. What we take from Microduck

[Microduck](https://github.com/pollen-robotics/microduck_rl) is an ~800 g, ~25 cm biped with 14 servos (5 per leg, 4 in the neck and head), trained with PPO at 50 Hz.

- **Scale of compute.** Its README requires a CUDA GPU and quotes 1–2 hours at 4096 parallel environments for a usable gait. We will have 1 to 4 environments, so our task must be much smaller: flat ground, forward only, fewer joints.
- **Hip roll.** Each Microduck leg has hip yaw and hip roll joints. Ours, as specified, does not (Section 4.2).
- **Reward lessons.** Its project notes recommend introducing smoothness penalties only after the skill appears, and logging each reward term separately. We adopt both.
- **Licensing.** The code is Apache 2.0, but the hardware design files are CC BY-SA-NC. We model our own robot from simple shapes and copy no meshes.

**Warning about visual references.** In the community [Hugging Face viewer](https://huggingface.co/kyoungsim/microduck), the walking code in `index.html` moves the body using `Math.sin(time * …)`. I found policy filenames only as display labels, with no ONNX or MuJoCo calls in that file. It is a good reference for appearance, but it is the kind of scripted animation this project must avoid.

---

## 4. Robot design

### 4.1 Starting specification

| Part | Shape | Size | Mass |
|---|---|---|---|
| Torso (includes a fixed decorative head) | Box | 0.08 × 0.09 × 0.10 m | 0.50 kg |
| Thigh ×2 | Capsule | 0.055 m long | 0.05 kg |
| Shank ×2 | Capsule | 0.055 m long | 0.04 kg |
| Foot ×2 | Box | 0.075 × 0.045 × 0.012 m | 0.06 kg |
| **Total** | | ~0.25 m tall | **0.80 kg** |

| Joint (per leg) | Range | Nominal pose |
|---|---|---|
| Hip pitch | −60° to +60° | slightly flexed |
| Knee pitch | 0° to 100° (one direction only) | ~30° bent |
| Ankle pitch | −45° to +45° | keeps the foot flat |

The nominal knees are bent because a straight leg is close to singular and cannot extend to push off.

**Motors.** PD position control with torque saturation:

`τ = clip(kp · (q_target − q) − kd · q̇, −τ_max, +τ_max)`

- Starting values: `kp = 3 N·m/rad`, `kd = 0.1 N·m·s/rad`, `τ_max = 0.4 N·m`, rotor armature `0.002 kg·m²`.
- Holding the full 0.8 kg on one leg with a 3 cm knee lever arm needs about 0.24 N·m, so 0.4 N·m leaves margin without giving the robot unrealistic strength.
- Toppling stiffness is `m·g·h ≈ 0.8 × 9.81 × 0.15 ≈ 1.2 N·m/rad`. Two ankles at `kp = 3` exceed this, so standing is feasible.

**Contact.** Feet collide with the floor (friction ~1.0). Torso and leg shapes also touch the floor so falls look correct. Self-collision is off at first; foot-to-foot collision is added if the legs cross.

**Measured in M1 (no policy, nominal pose held).** These are the passive baselines a learned balance policy must beat:

| Quantity | Value |
|---|---|
| Unassisted standing | Stable for 10 s, 0.81° tilt |
| Largest survivable 0.1 s push, forward / backward | 3.0 N / 2.5 N |
| Largest survivable 0.1 s push, left / right | 4.0 N / 4.0 N |
| One foot lifted, other joints held | Falls 0.6 s after the lift command |

### 4.2 Key issue: sideways balance

All six joints rotate in the forward/backward plane. When one foot lifts, gravity tips the body sideways, and no joint directly opposes it. The robot has only indirect means: foot width, step timing, and different leg extension on each side.

Sideways tipping grows with a time constant of about `√(h/g) = √(0.15/9.81) ≈ 0.12 s`, comparable to one step. Standing on two feet is fine; 3D *walking* is the hard part.

| Option | Joints | Assessment |
|---|---|---|
| A. Planar guide: torso cannot roll, yaw or move sideways | 6 | Easiest. Valid if disclosed, but it is not true 3D balance |
| B. Free 3D, wide feet reaching almost to the midline | 6 | Meets the original spec. Possible, but likely a shuffling gait that drifts in heading |
| C. Free 3D plus one hip-roll joint per leg | 8 | Gives direct lateral control. Best chance of a good 3D gait |

**Recommendation:**

1. Use **A** as a short pipeline test. If the robot cannot learn to walk here, the fault is in the environment or rewards, not in lateral balance.
2. Attempt **B**, as you specified, with a fixed budget of **3 seeds × 20 M steps**.
3. If B misses the walking criteria in Section 9, switch to **C**.

The robot file is generated from a configuration with `planar` and `hip_roll` switches, so changing option does not mean rewriting code. Moving from 6 to 8 joints does require retraining, because the network's input and output sizes change. The final demo will state which variant it shows. The planar variant will never be presented as full 3D walking.

---

## 5. System architecture

```
                 configs/*.yaml
                       │
   robot model ──► BipedEnv (Gymnasium) ◄── rewards / terminations / curriculum
   (MJCF)              │
        ┌──────────────┼─────────────────┐
        ▼              ▼                 ▼
   PPO training    evaluation       simulator server (Python)
   (SB3, 4 envs)   + plots          MuJoCo + trained policy
        │              ▲                 │  WebSocket: poses, contacts, stats
        ▼              │                 ▼
   runs/<name>/ ───────┘            browser (Three.js): draws only
   policy, config, logs             sends: speed, push, pause, reset
```

Rules that keep it correct:

- **One environment class** is used for training, evaluation and the demo.
- **Rewards and terminations are pure functions** of a state object, so they can be unit tested without training.
- **Each run folder is self-contained:** model, configuration, robot XML, seed, library versions and Git commit.
- **Fixed observation scaling** instead of running normalisation. Some inputs are always zero in planar mode; running statistics would shrink their variance to nearly zero and make them explode on moving to 3D. Fixed scales also remove a common cause of reloaded policies failing.

### Folder structure

```
BipedalRL/
├── PROJECT_PLAN.md
├── README.md
├── pyproject.toml               # pinned dependencies
├── configs/
│   ├── robot.yaml               # dimensions, motors, planar / hip_roll switches
│   ├── ppo.yaml
│   └── stages/                  # one file per curriculum stage
├── bipedal_rl/
│   ├── robot/
│   │   ├── config.py            # load robot.yaml, joint order
│   │   ├── build_model.py       # config -> MJCF, including PD motors
│   │   └── biped.py             # simulation wrapper used by everything else
│   ├── envs/
│   │   ├── biped_env.py         # Gymnasium environment
│   │   ├── observations.py
│   │   ├── rewards.py
│   │   └── terminations.py
│   ├── training/
│   │   ├── train.py             # start and resume runs
│   │   └── callbacks.py         # logging, checkpoints, periodic evaluation
│   ├── evaluation/
│   │   ├── evaluate.py          # trained policy against baselines
│   │   ├── push_test.py         # controlled pushes, frozen-pose control
│   │   └── plots.py             # learning curves, push recovery
│   └── runs.py                  # run folders: settings, checkpoints, hashes
├── simulator/
│   ├── server.py
│   └── web/                     # index.html, css, js, local copy of three.js
├── scripts/                     # view robot, benchmark speed
├── tests/
├── runs/                        # git-ignored
└── results/                     # selected final policies and figures
```

---

## 6. Environment definition

### 6.1 Observations (30 values for 6 joints, 36 for 8)

| Signal | Size | Purpose |
|---|---|---|
| Commanded forward speed | 1 | What to do |
| Gravity direction in the torso frame | 3 | Tilt, without Euler-angle singularities |
| Torso angular velocity | 3 | How fast it is tipping |
| Torso linear velocity, body frame | 3 | Speed tracking |
| Joint angles minus nominal | 6 | Leg pose |
| Joint velocities | 6 | Leg motion |
| Previous action | 6 | Allows smooth control |
| Foot contacts (left, right) | 2 | Gait state |

- Global x/y position and heading are excluded, so the policy cannot memorise places.
- Torso linear velocity is known exactly in simulation, but a real robot would have to estimate it. We will state this as a limitation.
- There is no clock or phase input. The rhythm has to emerge from learning.

### 6.2 Actions

`a ∈ [−1, 1]⁶`, mapped to `q_target = q_nominal + 0.5 rad × a` (0.25 rad for hip roll), clipped to joint limits. The network updates at 50 Hz; the PD motor runs at 250 Hz.

**Consequence for honesty:** a zero action holds the nominal pose, and the robot may stand passively that way. Merely standing is therefore *not* evidence of learning. Balance is judged by push recovery compared with a zero-action baseline.

### 6.3 Rewards

Continuous terms are multiplied by the control period (0.02 s). Weights are starting points.

| Term | Formula | Stand | Walk |
|---|---|---:|---:|
| Alive | 1 | +0.5 | +0.5 |
| Speed tracking | exp(−(v_x − v_cmd)² / 0.1²) | +1.0 | +2.0 |
| Upright | exp(−‖g_xy‖² / 0.05) | +1.0 | +0.5 |
| Torso height | exp(−(h − h₀)² / 0.02²) | +0.5 | +0.2 |
| Single support | 1 if exactly one foot is down and that phase has lasted < 0.35 s | 0 | +0.5 |
| Foot slip | Σ ‖v_foot,xy‖² while in contact | −0.1 | −0.1 |
| Sideways velocity | v_y² | −1.0 | −1.0 |
| Yaw rate | ω_z² | −0.05 | −0.05 |
| Roll/pitch rate | ω_x² + ω_y² | −0.02 | −0.02 |
| Action change | ‖a_t − a_{t−1}‖² | −0.05 | −0.01, then raised |
| Energy | Σ abs(τ · q̇), mean motor power in W | −0.02 | −0.02 |
| Torque | ‖τ‖² | −0.1 | −0.1 |
| Joint limits | distance past a soft limit | −1.0 | −1.0 |
| Fall (once, not scaled) | 1 | −2.0 | −2.0 |

The terms are grouped as upright posture (upright), balance (alive, height, roll/pitch rate), forward velocity (tracking, sideways, yaw), stepping (single support, slip), energy usage (energy, torque), control quality (action change, joint limits) and falling.

Reasoning:

- **Standing must not pay when walking is commanded.** At a 0.2 m/s command, a motionless robot gets only `exp(−4) ≈ 0.02` of the tracking reward. With a loose tolerance it could earn most of it by standing still.
- **The time cap on single support** stops the robot collecting reward by balancing on one leg.
- **No term rewards specific joint angles over time.** There is no reference motion. Alternating support is encouraged, but the joint movement that achieves it is learned.

| Likely exploit | Sign | Response |
|---|---|---|
| Stands still | Speed near 0 | Tighten tracking tolerance; reduce alive reward |
| Lunges forward and falls | High speed, short episodes | Increase fall penalty |
| Shuffles or vibrates | Many tiny contacts | Reward foot clearance; raise action-change penalty |
| Hops on one leg | Uneven left/right contact time | Add a symmetry measure or reward |

If no alternating gait appears, the documented fallback is a gait clock input with a contact-*timing* reward. It would be disclosed in the report, and the policy would still generate all joint motion.

### 6.4 Episode end

| Condition | Type |
|---|---|
| Torso height < 60% of nominal | Terminated |
| Tilt > 50° | Terminated |
| Torso, thigh or shank touches the floor | Terminated |
| Non-finite physics state | Terminated and logged as an error |
| Time limit: 10 s standing, 20 s walking | **Truncated** |

Truncation is not failure. SB3 needs the distinction to estimate the value of the unfinished episode; confusing the two teaches the agent that surviving is bad.

**Reset:** nominal pose with small random joint offsets, tilt and velocity, widening by stage.

---

## 7. Training

### 7.1 PPO starting configuration

| Parameter | Value |
|---|---|
| Environments | 4, sequential (`DummyVecEnv`); chosen from the M2 benchmark |
| Samples per update | 8192 in total (2048 per environment) |
| Minibatch / epochs | 512 / 5 |
| Learning rate | 3e-4, with `target_kl = 0.02` |
| Discount γ / GAE λ | 0.99 / 0.95 |
| Clip range / entropy coefficient | 0.2 / 0.0–0.005 |
| Networks | Separate actor and critic, 2 × 128 |
| Initial action std | ~0.35 (`log_std_init ≈ −1`) |
| Device | CPU |

### 7.2 Expected time

**M2 benchmark** (median of 3 interleaved runs; "rollout" includes an untrained 2 × 128 policy choosing the actions, as PPO does while collecting data; memory is PSS, including PyTorch):

| Joints | Layout | Envs | Env steps/s | Rollout steps/s | Memory (MiB) |
|---|---|---|---|---|---|
| 6 | sequential | 1 | 5,465 | 2,294 | 339 |
| 6 | sequential | 2 | 5,770 | 3,134 | 342 |
| **6** | **sequential** | **4** | **5,993** | **4,018** | **348** |
| 6 | parallel processes | 2 | 4,386 | 2,315 | 683 |
| 6 | parallel processes | 4 | 5,274 | 3,357 | 1,025 |
| 8 | sequential | 1 | 5,344 | 2,274 | 339 |

- **Decision: 4 sequential environments.** The gain comes from evaluating the policy once for 4 robots instead of once per robot.
- One environment step costs so little that sending it to another process costs more than it saves.
- At 4,018 steps/s, collecting 5 M steps takes ~21 min and 20 M takes ~83 min. PPO's learning phase comes on top (measured in M3, below).

**M3 smoke test** (49,152 steps per stage, seed 0). Full training runs at **~3,480 steps/s with ~370 MiB** of RAM (RSS); learning takes only ~0.24 s of each 2.35 s update, and 1, 2 or 4 PyTorch threads make no useful difference. That is ~5 min per 1 M steps and ~96 min per 20 M, plus periodic evaluation. Heating during long runs is not yet measured.

| 100 unseen episodes | Untrained network | After 49k steps | Zero action |
|---|---|---|---|
| Balance, with exploration noise: mean episode | 1.63 s | **3.24 s** | 5.26 s |
| Stand, with exploration noise: mean episode | 1.44 s | **5.24 s** | 10.00 s |
| Balance, no noise: survival | 11% | 16% | 11% |

- **PPO learns:** with the noise level held equal, episodes last longer by 1.4 ± 0.3 s (balance) and 3.4 ± 0.6 s (stand); 95% intervals over 100 paired episodes, one training seed.
- **Balance is not learned yet:** without noise, 16% against 11% is within chance. M4 must show a clear gap.
- An untrained network outputs almost zero, so without noise it behaves exactly like the zero-action controller. Every evaluation therefore includes both.

Rough training need *(est.)*: 1–3 M steps to stand, 10–30 M to walk. Reward tuning usually needs several attempts, so walking runs should go overnight.

### 7.3 Curriculum

| Stage | Task | Promotion test (100 unseen episodes) |
|---|---|---|
| S0 Stand | Hold position from small random starts | ≥ 95% survive 10 s |
| S1 Balance | S0 plus random 1–4 N pushes | ≥ 90% survive **and** clearly better than zero-action |
| S2 First steps | Command 0.10 m/s | ≥ 80% survive 10 s; mean speed ≥ 0.05 m/s; both feet alternate |
| S3 Walk | Commands 0.10–0.25 m/s, 10% standing episodes | Walking criteria in Section 9 |
| S4 Robust walk | Small pushes, friction and mass variation | ≥ 80% survive 20 s |

**Baselines without learning, measured in M2** (6 joints, 100 episodes per stage):

| Stage | Zero action: survived / reward | Random actions: survived / mean time |
|---|---|---|
| S0 Stand | 100% / 29.9 | 0% / 0.75 s |
| S1 Balance (2–6 N pushes; 1–4 N since M4: 67% / 24.7) | **11%** / 12.9 | 0% / 0.81 s |
| S2 First steps | 100% / 19.3, at 0.00 m/s | 0% / 0.75 s |
| S3 Walk | 100% / 34.2, at 0.00 m/s | 0% / 0.75 s |

S0 is solved without learning, so passing it proves nothing. S1 is a real balance test. In S2 and S3, survival alone proves nothing either; speed and alternating steps are what count.

Details that matter:

- **Balance comes first** because an untrained robot that falls within half a second gathers almost no useful walking data.
- **Exploration is reset between S1 and S2.** After standing is learned, the action noise becomes very small, and the robot may never try a step. We load the weights but restore the action std.
- **Smoothness penalties rise late**, after stepping appears.
- **Promotion depends on measured results**, not on step count.
- **Ablation:** also train walking from scratch. This tests whether the curriculum really helps and gives the report a real experiment.

### 7.4 M4 trial: 250k steps of balance

Run `balance_250k`: 253,952 steps, seed 0, pushes of 2–6 N. 91.8 s including evaluations; 3,418 steps/s while training; peak memory 421 MiB; no swap; at most 66 °C.

| 100 unseen episodes, no noise | Survival | Episode | Reward |
|---|---|---|---|
| Trained policy | 13% | 5.48 s | 13.79 |
| Untrained network = zero action | 11% | 5.26 s | 12.89 |

| Controlled pushes recovered (280 trials) | All | 2 N | 3 N | 4 N | 5–8 N |
|---|---|---|---|---|---|
| Trained policy | 33% | 100% | 75% | **57%** | 0% |
| Frozen pose (its average action, no sensing) | 27% | 100% | 75% | 12% | 0% |
| Zero action | 29% | 100% | 88% | 12% | 0% |

- **It reacts, a little.** On identical trials the policy recovered 19 pushes that its frozen pose did not, and lost 1. The gain is real for this policy but confined to 4 N, and comes from one training seed.
- **It is also worse somewhere:** it fails all 3 N forward pushes, which zero action survives.
- **It has not learned balance.** Survival is at the untrained level. Training reward rose from 0.2 to ~7.3 by 100k steps, then flattened (7.3 ± 0.2, then 7.8 ± 0.2 for the last two thirds). Most of that rise is the policy coping with its own exploration noise.

**What is physically possible** (`scripts/push_feasibility.py`, a search that knows each push in advance; same result for 6 and 8 joints):

| Push | Forward | Diagonal front | Sideways | Diagonal back | Backward |
|---|---|---|---|---|---|
| 3–4 N | possible | possible | possible | possible | possible |
| 5 N | possible | possible | not found | possible | possible |
| 6 N | possible | not found | not found | not found | uncertain |

So the S1 range of 2–6 N includes pushes that probably nothing can survive, mixed with recoverable ones the policy has not learned. The ≥ 90% survival target is not realistic for that range.

**Proposal:** do not extend this setup to 2 M steps. Lower the pushes to 1–4 N, train 500k steps (~3 min), and continue only if the policy beats both the frozen pose and zero action at 3–4 N. Then raise the force in stages and confirm with 3 seeds.

### 7.5 M4 trial: 500k steps with 1–4 N pushes

**Diagnosis before training**

- The reward is not the bottleneck. From the push onward, recovering is worth +5.55 (discounted) and falling −0.65, and the reward rate returns to its pre-push level once the robot is upright and still again. It was left unchanged.
- The initial exploration noise (std 0.37) knocks over even a robot that holds still, in 1.5 s. Lower noise (0.20 and 0.11) was tested in 150k-step runs and did **not** give better noise-free policies (68% and 70% survival against 74%), so it was left unchanged too.
- Only the push range changed, from 2–6 N to 1–4 N.

**Result** (`balance_500k_1to4N`: 507,904 steps, seed 0, 193.5 s, 3,394 steps/s while training, peak 419 MiB, no swap, 71 °C at most)

| 100 unseen episodes, no noise | Survival | Pushes recovered | Reward |
|---|---|---|---|
| Trained policy | 74% | 90% | 25.47 |
| Frozen pose | 65% | 86% | 23.71 |
| Holding still = untrained | 67% | 87% | 24.70 |

| Controlled pushes recovered (56 per direction) | All 8 directions | Forward | Backward | Left | Right |
|---|---|---|---|---|---|
| Trained policy | 87% | 57% | 64% | 86% | 100% |
| Frozen pose | 78% | 57% | 57% | 86% | 100% |
| Holding still | 78% | **71%** | 55% | 86% | 86% |

- **Against the frozen pose: better.** 9 episodes to 0, so the policy does use its sensors.
- **Against holding still: not established by this test.** 11 episodes to 4 (p ≈ 0.12). *A later test with 400 episodes did establish it; see Section 7.6.* In controlled pushes it is better in 8 of 56 force/direction conditions, worse in 2 and equal in 46 (p ≈ 0.11). The gains are mostly diagonal; forward is worse.
- Survival without noise has been flat since ~60–110k steps. More steps alone are not the answer.

**Underlying cause: the policy never discovers stepping** (`scripts/diagnose_balance.py`)

| Forward / backward push | Recovery by chance with training noise | If noise is held for 0.1 s |
|---|---|---|
| 3 N | 31% / 25% | 32% / 24% |
| 3.5 N | 2% / 2% | 6% / 11% |
| 4 N | 0% / 0% | 5% / 2% |

Every recovery the search found at 3.5–4 N forward or backward lifts the feet for 0.3–0.9 s and moves them 3–13 cm. The reward pays these well (+3.4 to +3.9, against about −1.1 for falling), but PPO can only reinforce what it sometimes experiences, and noise that changes every 20 ms almost never produces a coordinated step.

**Proposed redesign, one change at a time** (each 500k steps, ~3 min, same seed and tests)

1. **Exploration:** time-correlated noise, using SB3's built-in state-dependent exploration (`use_sde`), so that random actions last long enough to form a step.
2. **Reward:** a capture-point term that pays for getting the feet under the point where the robot is about to fall, `com + velocity · √(h/g)`. This gives useful feedback *during* a step, not only after surviving. It names no joint angles and no step timing.
3. Observations stay as they are: the state already contains tilt, velocities, joint angles and contacts.

**Pass criterion:** beat holding still in the 100 paired episodes (p < 0.05), be no worse in any cardinal direction, and recover some 3.5–4 N forward and backward pushes. Then confirm with 3 seeds.

### 7.6 M4 redesign trials: exploration and reward

Two runs, each changing one thing from `balance_500k_1to4N` (same seed, 507,904 steps, same pushes):

- `redesign_exploration`: SB3 state-dependent exploration, noise held for 0.1 s (`--sde`), starting strength matched to the plain noise at typical states.
- `redesign_capture`: plain noise, plus the capture-point reward (stage `balance_capture`).

| 400 fresh episodes, no noise, original reward | Survival | Pushes recovered | Reward | Against holding still | Against own frozen pose |
|---|---|---|---|---|---|
| Holding still | 59% | 83% | 22.88 | | |
| Original 500k run | 69% | 88% | 24.45 | 58 to 17 (p < 0.001) | 49 to 1 |
| Exploration | 69% | 87% | 24.40 | 66 to 26 (p < 0.001) | 117 to 0 |
| Capture reward | 60% | 83% | 22.26 | 31 to 25 (p = 0.50) | 29 to 21 |

| Controlled pushes recovered (28 per direction) | All 8 | Forward | Backward | Left | Right | 3.5–4 N forward/backward |
|---|---|---|---|---|---|---|
| Holding still | 78% | 71% | 57% | 86% | 86% | 0% |
| Original 500k run | 87% | 57% | 61% | 86% | 100% | 0% |
| Exploration | 87% | 57% | 68% | 86% | 86% | 0% |
| Capture reward | 83% | 61% | 54% | 82% | 86% | 0% |

- **Correction to 7.5:** with 400 episodes, the original run clearly beats holding still. 100 episodes were too few to show a 10-point difference.
- **Neither redesign beats the original run** (exploration: 28 episodes to 29). Neither meets the pass criterion: all remain worse than holding still on forward pushes, and none recovers a 3.5–4 N forward or backward push without noise.
- **Exploration fixed the cause it targeted, but the skill was not absorbed.** With its training noise, that policy now recovers 38–40% of 3.5 N and 19% of 4 N forward/backward pushes, against 0–2% before. Without noise it still recovers none. It also relies most on its sensors (117 to 0 against its frozen pose), and its validation survival was still rising at the end (76% at 115k steps, 84% at 508k).
- **The capture reward did not help.** The run peaked at 344k steps (that checkpoint: 70% survival, equal to the original run) and then got worse.
- One seed each, so small differences between runs mean little.
- The noise level logged for `redesign_exploration` was wrong (computed on an emptied buffer) and has been blanked; the applied noise was 0.43 at the start and 0.33 at the end. Training was unaffected, and the logging is fixed.

**Proposal:** drop the capture reward. Continue `redesign_exploration` for 1 M more steps, because it now experiences recoveries it can learn from and was still improving. Stop if it recovers no 3.5–4 N forward/backward pushes without noise by then. In that case move on to walking, where stepping is trained directly, and return to strong pushes with a policy that can already step.

### 7.7 M4: continuing the exploration run (stopped by the thermal guard)

`exploration_1500k` continues a copy of `redesign_exploration` with unchanged rewards, observations and PPO settings. It was meant to add 1 M steps and **stopped after 187,780** (at 695,684), because the kernel reported thermal throttling four times.

| 200 validation episodes, no noise | Survival | Reward | Forward 3 / 3.5 / 4 N | Backward 3 / 3.5 / 4 N |
|---|---|---|---|---|
| Holding still | | | **100%** / 0% / 0% | 0% / 0% / 0% |
| 508k (start) | 70% | 24.48 | 0% / 0% / 0% | 75% / 0% / 0% |
| 614k | 68% | 24.42 | 38% / 0% / 0% | 50% / 0% / 0% |
| 696k (end) | 67% | 24.26 | 0% / 0% / 0% | 0% / 0% / 0% |

On 400 separate test episodes the final policy survives 69%, against 59% for holding still (45 to 6, p < 0.001) and 69% at 508k (26 to 27).

- **No improvement so far, and no strong push recovered without noise.** The planned rule (400k steps without progress) was not reached, so this is an early indication, not the full trial.
- **Heat:** the sensor read at most 64 °C during training; peak memory was 422 MiB. The package throttle counter rose by 145 during the run. Each event since boot lasted at most 32 ms (4.2 s in total), so these are peaks too short for the sensor readings to show. A 34 s single-process evaluation afterwards reached 72 °C with no throttling.
- **The guard's pauses were ineffective** and are fixed: throttling triggered at 61–64 °C while the limit for resuming was 65 °C, so all three pauses ended at once and the run stopped early. Pauses now last at least 60 s. The event counts in that run's `events.log` are also about 12 times too high (every logical CPU repeats the package counter); that is fixed too.

### 7.8 M4: balance learned (one seed)

`exploration_1500k` was resumed at 695,684 steps with the laptop's Battery profile (CPU capped at 50%, no Turbo) and ran to 1,514,884. Rewards, observations and PPO settings were unchanged. 1,204 steps/s while training, 17.6 min including evaluations, 53–55 °C, no throttling, no pauses, peak memory 425 MiB.

| Validation, no noise (200 episodes; 8 trials per push) | Survival | Forward 3 / 3.5 / 4 N | Backward 3 / 3.5 / 4 N |
|---|---|---|---|
| Holding still | | 100% / 0% / 0% | 0% / 0% / 0% |
| 802k | 70% | 0% / 0% / 0% | 100% / 0% / 0% |
| 909k | 84% | 88% / 75% / 88% | 100% / 62% / 0% |
| 1,015k | 84% | 62% / 0% / 0% | 100% / 75% / 0% |
| 1,122k | 91% | 100% / 100% / 100% | 100% / 50% / 25% |
| 1,228k | 84% | 100% / 100% / 100% | 0% / 12% / 0% |
| **1,335k (best)** | **96%** | 88% / 88% / 75% | 100% / 100% / 62% |
| 1,441k | 90% | 88% / 88% / 75% | 100% / 100% / 88% |
| 1,515k (last) | 82% | 100% / 100% / 12% | 62% / 38% / 0% |

The best checkpoint was chosen by validation reward only, then tested on separate episodes:

| 400 test episodes, no noise | Survival | Pushes recovered | Reward | Against holding still |
|---|---|---|---|---|
| **Best checkpoint (1,335k)** | **96.5%** | **98.7%** | 27.78 | **150 to 0** |
| Last checkpoint (1,515k) | 82% | 93% | 25.85 | 111 to 19 |
| Start of this trial (508k) | 69% | 87% | 24.40 | 66 to 26 |
| Holding still | 59% | 83% | 22.88 | |

| Controlled pushes recovered (56 per direction) | All 8 | Forward | Backward | Left | Right |
|---|---|---|---|---|---|
| **Best checkpoint** | **96%** | 98% | 91% | 95% | 100% |
| Its frozen pose | 87% | 86% | 71% | 86% | 100% |
| Holding still | 78% | 71% | 55% | 86% | 86% |

- **It learned to step.** For 3.5–4 N forward and backward pushes it lifts its feet for 0.1–0.3 s and moves them 5–14 cm, without noise. Before, it recovered none of these pushes.
- **It reacts rather than just standing better:** 44 to 1 against its own frozen pose. The stance itself also became sturdier.
- **All pass criteria of 7.5 are met:** clearly better than holding still, no worse in any main direction, and strong forward/backward pushes recovered. The original ≥ 90% survival target is met too, for 1–4 N pushes.
- **Limits.** One training seed. Performance swings between checkpoints (82–96%), so the best checkpoint must be used, not the last. Backward 4 N and back-left pushes remain the weakest.
- **Correction to earlier conclusions:** more training *was* needed, but only together with persistent exploration; the plateau up to ~800k steps was not the final level.

### 7.9 M4: three training seeds

`balance_sde_seed1` and `balance_sde_seed2` repeat 7.8 from scratch: same environment, rewards and PPO settings, 1,507,328 steps each, no early stopping (seed 0 only improved after a long plateau). About 1,200 steps/s, 32 and 34 min, at most 60 °C, no pauses or throttling. The test was fixed beforehand: best checkpoint by validation reward, on the same 400 episodes and pushes as seed 0. One difference: seed 0 was trained in three sessions, with a resume at 508k and 696k steps.

| 400 test episodes, no noise | Best checkpoint at | Survival | Pushes recovered | Reward | Against holding still | Last checkpoint survival |
|---|---|---|---|---|---|---|
| Seed 0 | 1,335k | 96.5% | 98.7% | 27.78 | 150 to 0 | 82% |
| Seed 1 | 1,065k | 81% | 93% | 26.41 | 98 to 11 | 78.5% |
| Seed 2 | 852k | 70.5% | 88% | 24.66 | 87 to 41 | 40% |
| **Mean ± SD of 3 seeds** | | **83% ± 13** | **93% ± 5** | **26.3 ± 1.6** | | 67% ± 23 |
| Holding still | | 59% | 83% | 22.88 | | |

| Best checkpoint, recovered of 8 | Forward 3 / 3.5 / 4 N | Backward 3 / 3.5 / 4 N | All 448 controlled pushes |
|---|---|---|---|
| Seed 0 | 8 / 7 / 8 | 8 / 8 / 3 | 96% |
| Seed 1 | 8 / 0 / 0 | 8 / 8 / 1 | 91% |
| Seed 2 | 0 / 0 / 0 | 8 / 8 / 0 | 86% |
| Holding still | 8 / 0 / 0 | 0 / 0 / 0 | 78% |

- **Repeats:** every seed clearly beats holding still (p < 0.001), beats its own frozen pose (44 to 1, 67 to 0, 48 to 0), and recovers 3.5 N backward pushes.
- **Does not repeat:** recovery from strong forward pushes. Only seed 0 meets the full pass criterion of 7.5. Seed 1 recovers no 3.5–4 N forward pushes; seed 2 is also worse than holding still on forward pushes (43% against 71%).
- **Seed 2 got worse late in training.** Its last checkpoint recovers all forward pushes but only 57% of sideways ones (holding still: 86%), so it traded one direction for another. Strong-push validation covers forward and backward only and did not show this; the overall survival did.
- **Possible cause, not tested:** updates grow during training in all seeds (mean KL 0.015 to 0.022–0.023, above the 0.02 target) at a constant learning rate. A decaying learning rate is the usual remedy.
- **For the report:** quote the mean of the three seeds. Seed 0 is the best of three, not a typical result.

### 7.10 M5: first walking trial, set up before training

One seed, 499,712 steps (61 updates), directly in 3D, starting from the best balance checkpoint (`exploration_1500k`, 1,335k steps, sha256 `dd66e9d74069`). The planar test planned earlier is skipped because the starting policy already balances in 3D.

**Starting point, measured without training:** told to walk at 0.05–0.15 m/s, the balance policy survives every push-free episode but does not move (0.00 m/s). Any walking must come from this training.

| Change | Reason |
|---|---|
| New reward term `progress` = speed / commanded speed, limited to ±1 | The existing speed term already pays a standing robot 37% at 0.10 m/s and 78% at 0.05 m/s. `progress` pays it nothing |
| `single_support` is paid only when the feet alternate | Tapping one foot collected it before |
| Exploration noise reset from 0.28 to 0.32 | The balance policy survives 93% of 10 s with 0.28, 63% with 0.34, 15% with 0.41 |
| First 3 updates train only the critic | It has not seen the new reward, and its errors could destroy the starting policy |
| Learning rate decays from 3e-4 to 1e-4 | Possible remedy for the late swings in 7.9 |
| Strong-push validation in 4 directions, while walking | Forward and backward alone hid a sideways loss in 7.9 |

No reward term refers to joint angles over time, step timing or a reference motion.

**Curriculum** (`configs/stages/first_steps.yaml`). Every 50k steps, 40 noise-free episodes at the current level decide on promotion: ≥ 80% survive, ≥ 50% of the commanded speed, ≥ 5 forward steps per 10 s, ≥ 80% of steps alternate.

| Level | Speed (m/s) | Standing episodes | Pushes |
|---|---|---|---|
| 1 | 0.05–0.10 | 20% | none |
| 2 | 0.08–0.12 | 10% | 0.5–1 N |
| 3 | 0.10–0.15 | 10% | 1–2 N |

**Pass marks (S2), fixed beforehand,** for the best checkpoint by validation reward on 200 unseen episodes at 0.10 m/s, no noise: ≥ 80% survive 10 s; mean speed ≥ 0.05 m/s; ≥ 5 forward steps per 10 s; ≥ 80% of them alternate. A forward step means a foot is off the floor for ≥ 0.06 s and lands ≥ 1 cm further ahead while the other foot carries the robot. Baselines: standing still and the starting policy. Recovery from pushes while walking and the original balance task are reported as well (`python -m bipedal_rl.evaluation.walk_test`).

### 7.11 M5: first walking trial, results

`walk_trial_500k`: 499,712 steps in 12.2 min including evaluations (1,146 steps/s while training), 54–57 °C, no pauses or throttling, peak memory 413 MiB. The best checkpoint is at 401,408 steps.

| 200 unseen episodes at 0.10 m/s, no noise | Best checkpoint | Last checkpoint | Starting policy | Standing still | Pass mark |
|---|---|---|---|---|---|
| Survived 10 s | 100% | 100% | 100% | 100% | ≥ 80%: **pass** |
| Speed (m/s) | 0.142 | 0.162 | 0.000 | 0.000 | ≥ 0.05: **pass** |
| Forward steps per 10 s | 42.8 | 62.3 | 0 | 0 | ≥ 5: **pass** |
| Steps that alternate | 57% | 71% | – | – | ≥ 80%: **fail** |
| Distance forward (m) | 1.37 | 1.55 | 0.00 | 0.00 | |
| Step length (cm) | 3.6 | 3.5 | – | – | |
| Drift sideways (m) / turn | 0.23 / 14° | 0.35 / 22° | 0 / 4° | 0 / 1° | |

| No noise | Best checkpoint | Last checkpoint | Starting policy | Standing still |
|---|---|---|---|---|
| Pushes recovered while told to walk: 1 / 2 / 3 N | 100 / 95 / 68% | 100 / 90 / 68% | 100 / 100 / 95% | 100 / 100 / 88% |
| Balance task (1–4 N pushes) survived | 95.5% | – | 94.0% | 69.5% |

Best checkpoint at 0 / 0.05 / 0.10 / 0.15 / 0.20 m/s commanded: 0.00 / 0.06 / 0.14 / 0.20 / 0.24 m/s, surviving 100 / 100 / 100 / 92 / 92%.

- **Forward movement was learned.** The starting policy never moved; after ~340k steps the robot moves forward by stepping, stands still when told to, and changes speed with the command.
- **It is not yet a proper walk.** About 40% of the feet's forward movement happens while they touch the floor, mostly the right foot. One foot often steps twice in a row, and the feet flicker on and off the floor.
- **It never left curriculum level 1:** alternation stayed below 80%. It therefore never trained with pushes in this run.
- **Recovery while moving is weaker** than for the standing policies (3 N: 68% against 95%), which face an easier task because they are not moving. The original balance skill is kept.
- **Causes, from the reward it actually collected** (per second): sliding costs only 0.004 against 1.40 for `progress`, so it is practically free. `progress` stops growing at the commanded speed but falls below it, and the speed varies within each step, so going too fast is the safe choice. Alternation earns 0.17 of a possible 0.5.
- **Limits:** one training seed, 10 s episodes, flat floor.

### 7.12 M5: second walking trial, set up before training

`walk_trial2_500k`: one seed, 499,712 steps, starting from the best checkpoint of 7.11 (401k steps, sha256 `397d6e6d57e1`). Curriculum, tests and pass marks are those of 7.10. Three reward changes:

| Problem in 7.11 | Change | Reward per second for the existing gait at 0.10 m/s |
|---|---|---|
| Sliding was free | `foot_slip` weight -0.1 → -10 | -0.004 → -0.37 |
| Too fast was safer than too slow | `speed_match` replaces `progress` (weight 1.5): 1 at the commanded speed, 0 when standing, and equal cost on both sides | 1.41 → 0.72 |
| Alternation hardly paid | `single_support` weight 0.5 → 1.5 | 0.17 → 0.50 |

- **Walking still pays more than standing**, measured before training: 2.58 against 1.56 per second at 0.10 m/s, 2.55 against 1.97 at 0.05 m/s. With exploration noise: 2.15 against 1.32, and 1.65 against 1.32.
- **One other setting differs:** exploration noise stays at the starting policy's level. Resetting it upwards, as in the first trial, would halve this gait's survival under noise (50% to 27%).
- **Also compared:** the share of foot movement that is sliding (41% in 7.11, `scripts/gait_report.py`), and speed error.
- Rewards of the two trials are not comparable, because the reward changed.

### 7.13 M5: second walking trial, results

`walk_trial2_500k`: 499,712 steps in 11.7 min including evaluations, 54–57 °C, no pauses or throttling, peak memory 423 MiB. The best checkpoint is also the last one.

| 200 unseen episodes at 0.10 m/s, no noise | Trial 2 | Trial 1 | Standing still | Pass mark |
|---|---|---|---|---|
| Survived 10 s | 98.5% | 100% | 100% | ≥ 80%: **pass** |
| Speed (m/s) | 0.103 | 0.142 | 0.000 | ≥ 0.05: **pass** |
| Forward steps per 10 s | 52.0 | 42.8 | 0 | ≥ 5: **pass** |
| Steps that alternate | 84% | 57% | – | ≥ 80%: **pass** |
| Feet movement that is sliding (20 episodes) | 26% | 41% | – | |
| Step length (cm) | 3.2 | 3.6 | – | |
| Distance in the starting direction (m) | 0.79 | 1.37 | 0.00 | |
| Turned in 10 s | 56° | 14° | 1° | |
| Mean tilt | 4.7° | 2.4° | 0.8° | |

| No noise | Trial 2 | Trial 1 | Standing still |
|---|---|---|---|
| Survived 20 s at 0.10 m/s (100 episodes) | 97% | 100% | – |
| Survived 10 s at 0.12 / 0.15 m/s (100 episodes) | 96 / 45% | 95 / 96% | – |
| Pushes recovered while told to walk: 1 / 2 / 3 N | 95 / 98 / 68% | 100 / 95 / 68% | 100 / 100 / 88% |
| Balance task (1–4 N pushes) survived | 88% | 95.5% | 69.5% |

- **All S2 pass marks are met**, and each reward change did what it was meant to: less sliding, the commanded speed, and mostly alternating steps.
- **It veers left:** in 95% of episodes, by 55° on average in 10 s. Trial 1 turned less and in either direction. The only turning penalty is on the squared turning speed; a slow, steady turn costs almost nothing.
- **It falls when told to go faster than it was trained for:** 45% survive at 0.15 m/s, none of 40 episodes at 0.20 m/s. Training used at most 0.10 m/s, because the curriculum stayed at level 1: alternation was 79% at the last promotion test, just under the 80% required.
- **Recovery while walking did not improve**, and the balance task got somewhat worse (88% against 95.5%). This run had no pushes in training either.
- **Training was unstable at first:** noise-free survival was 0% from 57k to 172k steps, then recovered to 100% by 401k. Results were still improving when training stopped.
- **Limits:** one training seed, flat floor. Most, but not all, sliding is gone.

### 7.14 M5: third walking trial, set up before training

`walk_trial3_500k`: one seed, 499,712 steps, starting from the best checkpoint of 7.13 (sha256 `b97309b3fb87`). Curriculum, PPO settings and tests are unchanged. One reward change:

- **`heading_drift`, weight -4:** the rate at which the angle to the starting direction grows. Turning back is refunded, so an episode costs exactly its final deviation (4 per radian). It is paid as it happens because the policy senses turning speed but not direction, so a penalty on the angle itself would come too late to learn from.
- **Measured before training:** it costs the existing gait 0.44 per second at 0.10 m/s. Walking still pays more than standing: 3.19 against 1.55, with exploration noise 2.36 against 1.21.
- **A limit to expect:** the robot cannot know its direction after a push has turned it, so it can learn not to veer, but not to return to its course.

**Pass marks:** the four S2 marks of 7.10, plus an average turn of ≤ 20° in 10 s (56° in 7.13, 14° in 7.11). Also reported: the curriculum level reached, survival at 0.12 and 0.15 m/s, 20 s walks, pushes, and the balance task.

### 7.15 M5: third walking trial, results

`walk_trial3_500k`: 499,712 steps in 12.9 min including evaluations, 54–56 °C, no pauses or throttling, peak memory 430 MiB. The best checkpoint is also the last one. The curriculum reached level 2 at 287k steps and level 3 at 344k, and passed level 3's own test from 401k on.

| 200 unseen episodes at 0.10 m/s, no noise | Trial 3 | Trial 2 | Trial 1 | Standing still | Pass mark |
|---|---|---|---|---|---|
| Survived 10 s | 100% | 98.5% | 100% | 100% | ≥ 80%: **pass** |
| Speed (m/s) | 0.083 | 0.103 | 0.142 | 0.000 | ≥ 0.05: **pass** |
| Forward steps per 10 s | 65.6 | 52.0 | 42.8 | 0 | ≥ 5: **pass** |
| Steps that alternate | 98% | 84% | 57% | – | ≥ 80%: **pass** |
| Turned in 10 s | 16° | 56° | 14° | 1° | ≤ 20°: **pass** |
| Feet movement that is sliding (20 episodes) | 3% | 26% | 41% | – | |
| Drift sideways (m) | 0.08 | 0.48 | 0.23 | 0.00 | |
| Step length (cm) | 2.4 | 3.2 | 3.6 | – | |

| No noise | Trial 3 | Trial 2 | Trial 1 | Standing still |
|---|---|---|---|---|
| Survived 20 s at 0.10 m/s (100 episodes) | 100% | 97% | 100% | – |
| Survived 10 s at 0.12 / 0.15 m/s (100 episodes) | 100 / 100% | 96 / 45% | 95 / 96% | – |
| Survived 10 s at 0.20 m/s (40 episodes) | 52% | 0% | 92% | – |
| Pushes recovered while told to walk: 1 / 2 / 3 N | 100 / 98 / 85% | 95 / 98 / 68% | 100 / 95 / 68% | 100 / 100 / 88% |
| Balance task (1–4 N pushes) survived | **57%** | 88% | 95.5% | 69.5% |

Commanded 0 / 0.05 / 0.10 / 0.15 / 0.20 m/s, it walks at 0.00 / 0.02 / 0.08 / 0.15 / 0.21 m/s.

- **This is a regular walk:** left and right alternate almost without exception, the feet hardly slide, and it recovers from pushes about as well as a robot that only stands (94% against 96% of 120 trials).
- **It veers much less.** A bias of 16° to the right in 10 s remains.
- **Strong pushes while standing got worse:** the balance task is now below holding still. Undisturbed standing and 1–2 N pushes are unaffected; at 3–4 N it often falls to pushes from the front (backward and diagonally backward: 45–50% over all forces, starting balance policy 80–100%). Likely cause: walking training never uses pushes above 2 N, and only 10–20% of episodes are standing, so the skill is overwritten.
- **Slow commands are undershot** (0.02 at 0.05 m/s, 0.083 at 0.10 m/s), and 0.20 m/s is beyond the trained range.
- **Limits:** one training seed, flat floor.

### 7.16 M5: fourth walking trial, set up before training

`walk_trial4_500k`: one seed, 499,712 steps, starting from the best checkpoint of 7.15 (sha256 `0bc66885b1b3`). Rewards and PPO settings are unchanged.

- **New curriculum level 4:** 0.10–0.20 m/s, 25% standing episodes, pushes of 1–3 N. Before training, the starting policy survives 55% of its episodes without noise (standing still: 93%, but without walking).
- **Levels already mastered are skipped at step 0**, by the same noise-free test as before, so that the training goes to the new level.
- **The best checkpoint is now chosen on level 4** (100 validation episodes, highest reward). The fixed 0.10 m/s task used so far is already solved and would favour checkpoints without the new skills.

**Targets, for the best checkpoint on unseen episodes:**

1. The five marks of 7.14 still hold at 0.10 m/s.
2. ≥ 80% survive 10 s at 0.15 and at 0.20 m/s.
3. The balance task (1–4 N pushes while standing) is survived by ≥ 80%; it was 57% in 7.15 and is 69.5% for holding still.
4. ≥ 80% of 3 N pushes are recovered while walking.

The walking criteria of Section 9 (20 s at 0.20 m/s) are reported as well.

### 7.17 M5: fourth walking trial, results

`walk_trial4_500k`: 499,712 steps in 19.6 min including evaluations (longer than before because of the added level-4 validation), 55–57 °C, no pauses or throttling, peak memory 467 MiB. Levels 1–3 were skipped at step 0. The best checkpoint on level 4 is at 458,752 steps; its validation survival there rose from 51% to 82%. Level 4 was not mastered (65–70% of the 40 promotion episodes, 80% needed).

| Target set in 7.16 | Trial 4 | Trial 3 | Result |
|---|---|---|---|
| 1. At 0.10 m/s: survival / speed / steps per 10 s | 100% / 0.090 m/s / 64.5 | 100% / 0.083 m/s / 65.6 | pass |
| 1. At 0.10 m/s: alternation ≥ 80% | 79.8% | 98% | **narrow fail** |
| 1. At 0.10 m/s: turn ≤ 20° in 10 s | 21.2° | 16° | **narrow fail** |
| 2. Survival at 0.15 / 0.20 m/s ≥ 80% (100 episodes each) | 100 / 100% | 100 / 46% | pass |
| 3. Balance task ≥ 80% (200 episodes; holding still 69.5%) | 59% | 57% | **fail** |
| 4. 3 N pushes recovered while walking ≥ 80% (40 trials) | 92% | 85% | pass |

| Walking criteria of Section 9 (100 unseen episodes, 20 s at 0.20 m/s, no noise) | Trial 4 | Trial 3 | Required |
|---|---|---|---|
| Survived 20 s | 100% | 25% | ≥ 80% |
| Speed | 0.228 m/s (+14%) | 0.212 m/s | within 30% |
| Steps that alternate | 99% | 96% | repeatedly alternate |
| Left/right stance difference | 11% | 34% | < 25% |
| Sliding, both feet added, against distance | 0.86 m on 4.26 m | 0.89 m on 2.05 m | small |

- **The walking criteria are met by this seed.** The robot covers 4.3 m in 20 s, turning 32° on the way.
- **Slow walking became less regular:** level 4 contains no speeds below 0.10 m/s. Sliding at 0.10 m/s rose from 3% to 16%, and at 0.05 m/s it now stands still.
- **Standing balance was not repaired.** It stands without falling when undisturbed, but falls to backward pushes from 2 N on (0 of 16 trials).
- **Likely cause: it stands leaning back.** Told to stand, and before any push, the centre of mass moved further behind the middle of the feet with every trial:

| Policy | Balance (start) | Trial 1 | Trial 2 | Trial 3 | Trial 4 |
|---|---|---|---|---|---|
| Centre of mass behind the feet's midpoint (mm) | 2 | 2 | 7 | 14 | 17 |
| Backward pushes of 2 / 3 / 4 N recovered (16 each) | 100 / 100 / 56% | 100 / 100 / 6% | 100 / 100 / 0% | 94 / 0 / 0% | 0 / 0 / 0% |

  No reward term asks for a centred stance, and only ~2% of level-4 pushes are strong, roughly backward and given while standing, so the training rarely meets this case. The link is a correlation; it has not been tested by changing the stance alone.
- **Limits:** one training seed, flat floor.

### 7.18 M5: fifth walking trial, set up before training

`walk_trial5_500k`: one seed, 499,712 steps, starting from the best checkpoint of 7.17 (sha256 `398fa8759de5`). Two changes:

1. **Centred stance:** the existing `capture_point` term with weight 1 and a tolerance of 20 mm, now paid only when the command is 0. The leaning stance of trial 4 earns 43% of it, that of the original balance policy 97%.
2. **Level 4 covers 0.05–0.20 m/s** instead of 0.10–0.20.

The run starts directly at level 4 (`--start-level 4`). Trial 4's policy would narrowly fail level 1 (78.5% alternating steps, 80% needed) and could then spend the run without strong pushes.

**Targets:** the four of 7.16, the walking criteria of Section 9, and ≥ 80% of 2 and 3 N backward pushes recovered while standing (0% in 7.17). The method is frozen after this trial, whatever the result, and then repeated with two more seeds.

### 7.19 M5: fifth walking trial, results

`walk_trial5_500k`: 499,712 steps in 19.4 min including evaluations, 54–57 °C, no pauses or throttling, peak memory 442 MiB. The best checkpoint on level 4 is also the last one. It passed the level-4 test in every evaluation from 115k steps on.

| Target | Trial 5 | Trial 4 | Result |
|---|---|---|---|
| 1. At 0.10 m/s: survival / speed / steps per 10 s | 100% / 0.125 m/s / 96 | 100% / 0.090 m/s / 64.5 | pass |
| 1. At 0.10 m/s: alternation ≥ 80% / turn ≤ 20° in 10 s | 99% / 17° | 79.8% / 21° | pass |
| 2. Survival at 0.15 / 0.20 m/s ≥ 80% | 100 / 100% | 100 / 100% | pass |
| 3. Balance task ≥ 80% (holding still 69.5%) | **91%** | 59% | pass |
| 4. 3 N pushes recovered while walking ≥ 80% (40 trials) | 80% | 92% | pass, exactly at the limit |
| 5. Backward pushes of 2 / 3 N while standing ≥ 80% (16 each) | 100 / 100% | 0 / 0% | pass |

| Walking criteria of Section 9 (100 unseen episodes, 20 s at 0.20 m/s) | Trial 5 | Required |
|---|---|---|
| Survived 20 s | 100% | ≥ 80% |
| Speed | 0.182 m/s (-9%) | within 30% |
| Steps that alternate | 98% | repeatedly alternate |
| Left/right stance difference | 16% | < 25% |
| Sliding, both feet added, against path length | 0.78 m on ~3.6 m | small |

- **The stance fix worked and supports the explanation of 7.17.** The centre of mass is now 5 mm in front of the feet's midpoint instead of 17 mm behind it, and the lost recovery from backward pushes is back, including 4 N (16 of 16).
- **Slow walking is regular again** at 0.10 m/s: 99% alternation, 4% sliding. At 0.05 m/s it still barely moves (0.02 m/s).
- **It does not walk straight at every speed.** Average turn over 20 s (20 episodes per speed):

| Commanded | Trial 3 | Trial 4 | Trial 5 |
|---|---|---|---|
| 0.10 m/s | -35° | +43° | +36° |
| 0.15 m/s | -59° | +5° | +25° |
| 0.20 m/s | -18° (75% fell) | -39° | **-179°** |

  At 0.20 m/s trial 5 walks a half circle. The criteria of Section 9 do not cover direction and so do not show this. The size and side of the turn change with every trial and speed. The robot has no sensor for its direction, so it cannot correct such a drift; the `heading_drift` reward only discourages it. A direction input would be the proper remedy, but would mean retraining from the balance stage.
- **Limits:** one training seed, flat floor, and five trials whose settings were adjusted to this seed. That makes repetition with new seeds essential.

### 7.20 M5: three-seed test of the frozen method, set up before training

No code or setting changes from here. Three runs, one after the other, 1.5 million steps each, with the final reward and all four curriculum levels, starting at level 1 (levels already mastered at step 0 are skipped):

| Run | Seed | Starts from the best checkpoint of | sha256 |
|---|---|---|---|
| `walk_seed0` | 0 | `exploration_1500k` | `dd66e9d74069` |
| `walk_seed1` | 1 | `balance_sde_seed1` | `e58d6d54c5ff` |
| `walk_seed2` | 2 | `balance_sde_seed2` | `2579d1af3866` |

Command: `train --stage first_steps --name walk_seedN --seed N --steps 1500000 --init-from <run> --settings configs/ppo_walk.yaml --eval-every 100000 --cool-below 55`

- **Why seed 0 again:** trial 5 is the end of five trials with changing rewards. It is not a result of this method and is not counted as one of the three.
- **Reported for every seed, whatever the outcome:** the best checkpoint, chosen on validation episodes of level 4 only, and mean and spread over the three seeds. No seed is repeated, extended or replaced.
- **Targets per seed:** those of 7.19 (0.10 m/s: ≥ 80% survival and alternation, speed within 30%, turn ≤ 20° in 10 s; ≥ 80% survival at 0.15 and 0.20 m/s; balance task ≥ 80%; 3 N pushes while walking ≥ 80%; 2 and 3 N backward pushes while standing ≥ 80%) and the walking criteria of Section 9.
- **The method counts as repeatable** if all three seeds meet the walking criteria of Section 9.
- **Also reported, without a target:** turn over 20 s at 0.10, 0.15 and 0.20 m/s, because trial 5 walked a half circle at 0.20 m/s.
- **Known weak point:** the starting policies differ (balance task 96.5 / 81 / 70.5%), so the spread covers both training stages, not walking alone.

### 7.21 M5: three-seed test of the frozen method, results

All three runs completed 1,507,328 steps (38.5 / 36.7 / 40.1 min including evaluations), one after the other, at up to 57 °C, with no pauses or throttling and at most 453 MiB.

**All three seeds learned to walk at 0.10 m/s from a policy that only balanced, but only seed 2 meets every walking criterion of Section 9. By the rule of 7.20 the method is not yet repeatable.**

| Target (unseen episodes, no noise) | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Seeds that pass |
|---|---|---|---|---|---|
| 0.10 m/s: survival (200 episodes) ≥ 80% | 100% | 99.5% | 100% | 99.8% | 3 of 3 |
| 0.10 m/s: speed, within 30% | 0.089 | 0.093 | 0.094 | 0.092 | 3 of 3 |
| 0.10 m/s: alternation ≥ 80% | 89% | 100% | 91% | 93 ± 6% | 3 of 3 |
| 0.10 m/s: turn in 10 s ≤ 20° | 5° | 4° | 3° | 4° | 3 of 3 |
| 0.15 m/s: survival ≥ 80% | 100% | 82% | 100% | 94% | 3 of 3 |
| 0.20 m/s: survival, 10 s (100 episodes) ≥ 80% | 100% | **20%** | 100% | 73 ± 46% | 2 of 3 |
| Balance task (200 episodes) ≥ 80%; holding still 69.5% | **70.5%** | **64%** | **55.5%** | 63 ± 8% | **0 of 3** |
| 3 N pushes while walking (40 trials) ≥ 80% | 80% | **42%** | **52%** | 58 ± 20% | 1 of 3 |
| 2 / 3 N backward pushes while standing (16 each) ≥ 80% | 100 / 100% | 100 / 100% | 100 / **6%** | | 2 of 3 |

| Walking criteria of Section 9 (100 episodes, 20 s at 0.20 m/s) | Seed 0 | Seed 1 | Seed 2 | Required |
|---|---|---|---|---|
| Survived 20 s | 100% | **10%** | 100% | ≥ 80% |
| Speed (m/s) | 0.179 | 0.231 | 0.160 | within 30% |
| Steps that alternate | 99.9% | 95% | 99.8% | repeatedly alternate |
| Left/right stance difference | **27.7%** | 9.9% | 9.3% | < 25% |
| All met | no, narrowly | no | **yes** | |

| Average turn over 20 s (20 episodes per speed) | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| 0.10 m/s | -9° | +9° | 0° |
| 0.15 m/s | -35° | -32° | +64° |
| 0.20 m/s | -45° | +11° (most fell) | +43° |

- **Walking replaced balance.** On the same episodes the starting policies survive 94 / 82 / 76% of the balance task; after walking training it is 70.5 / 64 / 55.5%, on average no better than holding still. Trial 5's 91% was not reproduced.
- **Little or no training on the hardest level.** Finding the first steps took most of the run: level 1 was passed at 958k, 1,384k and 1,065k steps. The chosen checkpoints had 336k, 0 and 0 steps on level 4, the only level with speeds above 0.15 m/s, pushes above 2 N and 25% standing episodes. Trial 5 had 500k steps on level 4, after 2 million steps in earlier trials. This probably explains much of the difference, but is not proven: seed 2 trained 230k steps on level 4 without improving on its earlier checkpoint.
- **Gait:** 13–18% of the foot movement at 0.10 m/s is sliding (trial 5: 4%). Seed 0 shows short extra floor contacts and repeated steps.
- **Direction** is better than in trial 5 at 0.20 m/s (-179°), but all seeds still drift at 0.15 m/s.
- No seed was repeated, extended or replaced; earlier runs are unchanged (checked by hash).

### 7.22 M5: 500k more steps on level 4 for each seed, set up before training

A separate experiment; the result of 7.21 stands. **Question:** did the three seeds fall short because they had little or no training on level 4?

| Run | Seed | Starts from the best checkpoint of | sha256 | Steps already trained on level 4 |
|---|---|---|---|---|
| `walk_seed0_level4` | 0 | `walk_seed0` | `77d5ee1b98bd` | 336k |
| `walk_seed1_level4` | 1 | `walk_seed1` | `766dc85cffa5` | 0 |
| `walk_seed2_level4` | 2 | `walk_seed2` | `cf77f33c99c4` | 0 |

- **Method:** exactly that of trial 5: 500,000 steps, `--start-level 4`, `configs/ppo_walk.yaml`, evaluation every 50k steps. The learning rate starts again at 3e-4 and falls to 1e-4. No change to code, reward or levels.
- **Targets, tests and test episodes:** those of 7.20 and 7.21, so that before and after are compared on the same episodes. The method counts as repeatable if all three seeds meet the walking criteria of Section 9.
- **Supports the explanation:** seeds 1 and 2 improve clearly on level-4 skills (survival at 0.20 m/s, 3 N pushes, balance task). **Speaks against it:** the balance task stays near 69.5%, the score of holding still.
- **Limits:** there is no control group that trains 500k steps on another level, so a gain could also come from more training in general or from the restarted learning rate. The test episodes have been used once already, but not to choose anything.
- Every seed is reported; none is repeated or extended.

### 7.23 M5: 500k more steps on level 4, results

Three runs of 507,904 steps (19.7 / 18.9 / 19.5 min including evaluations), one after the other, at up to 57 °C, no pauses or throttling, at most 452 MiB. **Still only seed 2 meets every walking criterion of Section 9: more level-4 training did not make the method repeatable, and it did not bring the balance back.**

Chosen checkpoints (best level-4 validation reward, the rule fixed in advance): seed 0 **step 0**, so its policy is unchanged; seed 1 step 172k; seed 2 step 401k.

| Same test episodes as 7.21 | Seed 0 (unchanged) | Seed 1: before → after | Seed 2: before → after | Seeds that pass |
|---|---|---|---|---|
| 0.10 m/s: survival | 100% | 99.5 → 99.5% | 100 → 100% | 3 of 3 |
| 0.10 m/s: alternation | 89% | 100 → 99% | 91 → 94% | 3 of 3 |
| 0.10 m/s: turn in 10 s | 5° | 4 → 2° | 3 → 4° | 3 of 3 |
| 0.15 m/s: survival | 100% | 82 → 90% | 100 → 100% | 3 of 3 |
| 0.20 m/s: survival, 10 s | 100% | 20 → **0%** | 100 → 100% | 2 of 3 |
| Section 9 criteria (20 s at 0.20 m/s) | no: stance difference 27.7% | no → **no** | yes → yes | 1 of 3 |
| Balance task (holding still 69.5%) | **70.5%** | 64 → **66.5%** | 55.5 → **42%** | 0 of 3 |
| 3 N pushes while walking (40 trials) | 80% | 42 → **40%** | 52 → **72%** | 1 of 3 |
| 3 N backward pushes while standing (16) | 100% | 100 → **19%** | 6 → **75%** | 1 of 3 |
| Turn over 20 s at 0.20 m/s | -45° | most fell | +43 → +17° | |

**Secondary check, decided after seeing that seed 0's chosen policy was step 0:** the final policy of each run, after all 507,904 steps. It does not replace the result above.

| Final policies | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| 0.20 m/s: survival, 20 s (100 episodes) | 100% | 100% | 100% | 100% |
| 0.20 m/s: speed (m/s) / stance difference | 0.173 / 11% | 0.199 / **28%** | 0.175 / 19% | |
| Section 9 criteria | yes | no, narrowly | yes | 2 of 3 |
| Balance task | 51.5% | 52.5% | 42.5% | **49%** |
| 3 N pushes while walking | 80% | 42% | 52% | 58% |

- **Fast walking: the explanation of 7.21 is supported, by the secondary check only.** After the full 500k steps on level 4 all three seeds survive every 20 s walk at 0.20 m/s, also seed 1, which survived 10% before.
- **Balance: the explanation is refuted.** With 500k more steps on the level that has the most standing practice, the balance task fell further, from 63% to 60% (chosen) or 49% (final), below holding still. Trial 5's 91% remains a single result.
- **The rule that picks the best checkpoint is weak.** For seed 1 it chose 33.48 against 33.33 for the final policy, a difference far within the noise of 100 episodes, and so picked a policy that falls at 0.20 m/s. The average reward over all speeds hides such a failure.
- **Possible causes of the balance loss, not tested:** level 4 pushes only up to 3 N, while the balance task goes to 4 N; only 25% of its episodes are standing; one network has to do both tasks without being told more than the commanded speed.
- Every seed is reported; earlier runs are unchanged (checked by hash).

### 7.24 M7: walking without the balance stage (ablation), set up before training

**Question:** does learning to balance first help the robot learn to walk? Three runs, one after the other, exactly like
`walk_seed0`–`2` (7.20) except that the network starts untrained instead of from a balancing policy:

`train --stage first_steps --name scratch_seedN --seed N --steps 1500000 --sde --settings configs/ppo_walk.yaml --eval-every 100000 --cool-below 60`

- **Same in both groups:** rewards, four levels and their promotion rule, PPO settings, 1.5 M walking steps, seeds 0–2, choice of the best checkpoint, test episodes (7.21, 7.23).
- **Compared, for every seed whatever the outcome:** the level reached and when; the 0.10 m/s targets of 7.20 (survival, speed, alternation, turn); the walking criteria of Section 9 (20 s at 0.20 m/s); the balance task; pushes while walking.
- **Main measure:** how many seeds pass all four 0.10 m/s targets. With the balance stage: 3 of 3.
  - 0 or 1 of 3 from scratch: the balance stage helps, at this number of walking steps.
  - 3 of 3 from scratch: it is not needed for slow walking, and the report must say so.
  - 2 of 3: undecided.
- **Known limit:** the walking steps are equal, not the total. With the balance stage the robot had about 3 M steps in all, from scratch 1.5 M. So a failure from scratch may also mean "too little training"; only a longer run could tell. A success from scratch is not affected by this.
- **Checked first:** the first 49,152 steps of `walk_seed0`, repeated with today's code, give exactly the same learning log, so code added since then does not affect the comparison.
- Three seeds are few: only a large difference can be seen. No seed is repeated, extended or replaced, and no setting is changed in between.

### 7.25 M7: ablation result: without the balance stage, 0 of 3 seeds learn to walk (2026-12-27)

`scratch_seed0`–`2`, 1,507,328 steps each, set up and judged as fixed in 7.24. 200 unseen episodes of 10 s at 0.10 m/s:

| Policy | Survived | Until fall/end | Speed (m/s) | Alternating | 3 N pushes while told to walk | Balance task | Four targets |
|---|---|---|---|---|---|---|---|
| With balance stage, seeds 0/1/2 | 100/99.5/100% | 10.0 s | 0.089/0.093/0.094 | 89/100/91% | 80/42/52% | 70.5/64/55.5% | **3 of 3** |
| From scratch, chosen checkpoint | 100/100/100% | 10.0 s | 0.001/0.001/0.000 | no steps | 88/88/88% | 75.5/76/69.5% | **0 of 3** |
| From scratch, last checkpoint | 0/0/0% | 2.5/1.9/1.7 s | 0.120/0.130/0.134 | 65/76/84% | 10/0/2% | 60/68.5/41% | 0 of 3 |

- **Verdict by the fixed rule: the balance stage helps, at this number of walking steps.**
- **Chosen checkpoints** are from steps 106,496, 106,496 and 0: policies that stand (holding still: balance 69.5%). Standing earned more reward than any later attempt at walking, so the validation rule kept them. The last checkpoints were tested in addition, decided afterwards; the verdict is the same.
- **Levels:** no seed left level 1 (with the balance stage it was passed at 958k, 1,384k and 1,065k steps).
- **Section 9 criteria** (100 episodes of 20 s at 0.20 m/s): none. Chosen: all survive, 0.00 m/s. Last: all fall after 0.8 to 1.0 s.
- **What happened:** for about 530k steps they stood, leaning more and more forward; then they began to move and fell. Seed 0 came closest: in training evaluations up to 16% survival at 0.10 m/s, but 0% at the end.
- **Limit:** about 3 M steps in all with the balance stage, 1.5 M without. Longer training from scratch might still work; this experiment cannot tell.
- **Temperature:** one pause per run for throttling (at 286k, 621k and 132k steps); hottest readings 82, 88 and 91 °C. The first pause very likely came from rendering slides at the same time. Seed 2 was briefly above the 90 °C limit and paused. The throttling counter rose from 122 to 2,167 over the three runs, nearly all of it not seen by the guard, which starts counting anew after a pause; the source is not known. 28 more events during the tests. Pauses do not change what is learned.

---

## 8. Interactive simulator

**Server:** Python runs `BipedEnv` and the trained policy in real time and streams body poses over a WebSocket. **Browser:** Three.js interpolates and draws them.

Running MuJoCo in the browser through WebAssembly is possible, since [official bindings](https://github.com/google-deepmind/mujoco/blob/main/wasm/README.md) exist. However, their README describes them as work in progress, and we would need a second copy of the control code. It is a possible extension if you want a shareable web page.

**Interface:**

- Full-screen dark 3D scene with shadows, a grid floor, and an orbit/follow camera
- Controls: speed slider, push button, pause, reset, slow motion
- **Policy selector: untrained / standing / walking / zero action.** This is the clearest live proof of learning
- Live panel: speed against command, torso tilt, foot contacts, joint targets and torques
- Training panel: learning curves read from the real run logs

**Evidence that the policy is in control:** the page shows the checkpoint name and its hash. Pushing the robot changes its actions, and selecting the untrained policy makes the same robot fail.

### 8.1 M6: first version, results

`python -m bipedal_rl.simulator`, then http://localhost:8000. Code in `bipedal_rl/simulator/`, offered checkpoints in `configs/simulator.yaml`. New package: `aiohttp` 3.14.5; Three.js 0.188.0 is a local copy. The server is reachable from this computer only.

| M6 criterion | Measured | Result |
|---|---|---|
| Real time at 50 Hz | 1.002 simulated seconds per second | pass |
| At least 30 FPS | 60 at 1920 x 1080 (integrated graphics, Battery profile, headless Chrome); longest frame 19 ms | pass |
| Matches offline evaluation from the same seed | trial 5's policy, 10 test episodes of 500 steps: every joint position identical | pass |

The server uses 18.5% of one core and 361 MiB, at 56 °C, and stops computing while no page is open.

**Live use of the policies** (one simulated robot, not a replacement for the tests of Section 7):

| Controller | 10 s asked for 0.10 m/s | Falls in 24 pushes of 2 N | of 3 N |
|---|---|---|---|
| Walking (trial 5) | 1.26 m | 0 | 7 |
| Balancing (told to stand) | 0.00 m | 0 | 0 |
| Untrained | 0.00 m | 0 | 6 |
| Holding still | 0.00 m | 0 | 6 |

- The walking policy did not fall while its speed changed every 4 s for 4 min, although the speed never changed within an episode in training, nor in 3 min at 0.20 m/s, where it walks in circles.
- **Correction to the design above:** the untrained network does not fall by itself. Its actions are almost zero, so the motors hold the pose. The visible proof of learning is that it does not walk when asked, and falls to pushes the balancing policy survives.
- **Changes from the design:** joint targets are not shown; footprints and a foot-contact strip are.
- In the learning curve, the share of alternating steps counts as 0 below 5 steps per 10 s. Trial 1 otherwise shows 100% early on, from a single step.

### 8.2 M6: objects and a new look

- **Objects** (`configs/simulator.yaml`): a football (7 cm, 15 g) and three light blocks, simulated by MuJoCo with the robot. The policy cannot sense them. Foot sensors and fall detection count the floor only. Trial 5's policy walked 20 times for 15 s at each of 0.10, 0.15 and 0.20 m/s with them in its path: no falls in 60, and the ball was kicked up to about 3 m. A click on the floor puts the ball there.
- **"Objects" off** is exactly the training world: again identical to offline evaluation in 10 of 10 episodes.
- **Look:** the robot is drawn by `web/robot_look.js`. This is decoration; the simulated shapes are unchanged and shown by "Physics view".

### 8.3 Proposal: walk to a clicked point (needs training, not started)

The present policy knows only a forward speed and cannot sense its direction, so no honest code can make it steer. The body is able to turn: existing walkers drift at up to about 10 deg/s, to either side.

1. **New input:** the angle between where the robot faces and where it should go (sine and cosine), 30 to 32 observations. The page would compute it from the clicked point; the network must do all the turning.
2. **Warm start** from trial 5: its network gets two inputs with zero weights, so it begins with exactly the same walk.
3. **Reward:** for turning towards and holding the direction, in place of `heading_drift`. **Curriculum:** small angles first, then up to 180 degrees.
4. **First trial:** 500,000 steps, one seed. **Targets:** reach within 10 cm at least 80% of random points 0.5 to 1 m away without falling, and at least 80% survival in the present walking test. Baseline: trial 5, which ignores the point.

It would also address the known weakness that the robot does not keep its direction.

### 8.4 First steering trial, set up before training

`steer_trial1_500k`: stage `steer`, 500,000 steps, seed 0, from trial 5's best checkpoint (sha256 `c565ae78f4d8`), settings `configs/ppo_walk.yaml`, evaluation every 100,000 steps.

- **The policy** gets sine and cosine of the angle to the target point. In training, points lie 0.5 to 1 m away; reaching one (10 cm) gives a new one. Nothing outside the network turns the robot.
- **Reward:** that of `first_steps`, with `heading_drift` (-4) now measured against the point, `facing` (1 per second when facing it, 0 when facing away) and `reached` (5 per point). The rewarded speed halves when facing away, so that the robot can turn on a small radius.
- **Levels:** points within 30, 75 and 180 degrees of straight ahead. Promotion also needs 0.7 points per 10 s. The best checkpoint is the one that reaches most points on the last level.

**Targets** (`point_test.py`, unseen episodes, no noise, best checkpoint):

1. At least 80% of 200 points in all directions reached at 0.10 m/s, without falling within 30 s.
2. Straight ahead for 20 s at 0.10 m/s: survival and alternation at least 80%, turn at most 20 degrees.

Also reported: success by direction, 0.15 and 0.20 m/s, pushes, the balance task, and the starting policy on the same trials.

### 8.5 First steering trial, results

`steer_trial1_500k`: 507,904 steps in 20.4 min including evaluations, up to 60 °C, no pauses or throttling, at most 443 MiB. Best checkpoint: the last one. It passed level 1 at 426k and level 2 at 508k steps, so it **never trained on level 3** (points in all directions).

| 200 unseen points, 0.5 to 1 m away | Reached without falling | Ahead (0-45 deg) | Side (45-135) | Behind (135-180) | Before this training |
|---|---|---|---|---|---|
| 0.10 m/s (**target 1: 80%**) | **77%, missed**; 22% fell | 100% | 72% | 64% | 4.5% |
| 0.15 m/s | 93%; none fell | 98% | 89% | 96% | 3.5% |

| Straight ahead for 20 s (100 episodes) | Survival | Speed | Alternation | Turn | Before: turn |
|---|---|---|---|---|---|
| 0.10 m/s (**target 2, met**) | 100% | 0.100 | 95% | 12 deg | 36 deg |
| 0.20 m/s | 100% | 0.174 | 100% | 30 deg | 164 deg |

- **It steers by itself.** It has the same body as before; only the direction input and the training are new. The half circle at 0.20 m/s is largely gone, because it now senses its direction.
- **Right turns at 0.10 m/s are the weak point.** Asked to face 90 or 135 degrees to the right, it turned at 6 to 7 deg/s and fell in 5 of 6 trials each; to the left at 16 to 18 deg/s without a fall.
- **Balance was kept:** balance task 89% (holding still 69.5%, trial 5 91%), pushes of 1/2/3 N while walking 100/100/90%.
- **Limits:** one seed. Points nearer than 0.5 m were not trained: it can circle them.

**In the simulator** the policy "Goes where you click" uses this checkpoint, at 0.15 m/s unless changed. The page passes on only the direction. (An earlier claim of 30 points reached in a row was wrong: an error in the simulator counted every click after the first as reached at once. Corrected measurement in 8.7.) "Chase ball" aims 30 cm behind the ball: no falls in 2 min at each of 0.10, 0.15 and 0.20 m/s, and the ball travelled 12 to 20 m.

### 8.6 Second steering trial, set up before training

`steer_trial2_500k`: 500,000 steps, seed 0, from trial 1's best checkpoint (sha256 `cd8e8585dbb9`), otherwise as in 8.4. Two changes: it starts on level 3 (`--start-level 3`; points in all directions, never trained so far), and that level now has points from 0.2 m instead of 0.5 m.

**Targets** (`point_test.py`, 200 points each, best checkpoint):

1. Points 0.5 to 1 m away: at least 80% reached without falling, at 0.10 and at 0.15 m/s.
2. To the right (45 to 135 degrees) at 0.10 m/s: at least 80%.
3. Points 0.2 to 0.5 m away, 0.10 m/s: at least 80%.
4. Kept: straight for 20 s at 0.10 m/s with survival and alternation at least 80% and at most 20 degrees of turn; balance task at least 80%.

The far points are the same 200 as in 8.5, so that before and after are compared on equal terms; nothing was selected on them.

### 8.7 Second steering trial and the mirror, results

**Trial 2 failed.** `steer_trial2_500k`: 507,904 steps in 20.4 min, up to 62 °C, one pause (94 throttling events in the first seconds, with the laptop back on its Balanced profile; moved to the efficiency cores, none after that), at most 430 MiB. Best checkpoint: the last one.

| 200 points each | Trial 2 | Trial 1 | Target |
|---|---|---|---|
| 0.5 to 1 m, 0.10 m/s | **51%**, none fell | 77%, 22% fell | 80%, missed |
| 0.5 to 1 m, 0.15 m/s | **67.5%** | 93% | 80%, missed |
| To the right, 0.10 m/s | **0%** | 44% | 80%, missed |
| 0.2 to 0.5 m, 0.10 m/s | **51%** | 74.5% | 80%, missed |
| Straight, 0.10 m/s: survival / alternation / turn | 100% / 83% / 7 deg | 100% / 95% / 12 deg | met |
| Straight, 0.10 m/s: speed | 0.047 m/s | 0.100 m/s | |
| Balance task | **35.5%** | 89% | 80%, missed |

It stopped falling by hardly moving. Trial 1 stays the policy in use.

**The mirror** (`evaluation/mirror.py`). Trial 1 turns left well and right badly, although the robot is symmetric. For a target more than 30 degrees to the right, the network now sees the mirror image of the situation and its actions are swapped between the legs. Every action still comes from the network, but the rule is ours and not learned: **say so when reporting these results**. A test confirms that mirrored actions give the mirrored motion.

| Trial 1, 100 new points each | Without mirror | With mirror |
|---|---|---|
| 0.5 to 1 m, 0.10 m/s | 77%, 23% fell | **95%, none fell** |
| 0.5 to 1 m, 0.15 m/s | 92% | **98%** |
| 0.2 to 0.5 m, 0.10 m/s | 73%, 25% fell | **94%, none fell** |
| 0.2 to 0.5 m, 0.15 m/s | 55% | 38% (circles them) |
| 0.5 to 1 m, 0.20 m/s | 3% | 3% (hardly turns) |

**In the simulator** the steering speed is therefore limited to 0.15 m/s, and to 0.10 m/s within 0.5 m of the point. 50 clicks one after another, 0.2 to 1 m away in any direction, 30 s each: 48 reached and no fall with the slider at 0.15 or 0.20 (median 8 s), 40 reached and 2 falls at 0.10. The misses were nearly all behind the robot.

**Limits:** one seed.

### 8.8 Getting up after a fall, set up before training

**Can the body do it?** A search over motor commands (cross-entropy method, no learning, its movements are not used anywhere) found no way to get up with the usual joint ranges, from the back, front or side; nor with 2.5 times the motor torque (back and front tested). With joints that bend further it found one from all three, at the normal torque. So the range is the limit, not the strength. Not finding a way is strong evidence, not proof.

**Flexible robot** (`variant.flexible`): hip -90 to 90 degrees (was +-60), knee 0 to 150 (was 0 to 100), ankle +-75 (was +-45). Same masses, motors and standing pose. The lower legs and feet now collide with the body, so the legs cannot pass through it. Trial 5 walks and steering trial 1 reaches points exactly as before in this body, so one robot can do everything.

**Task** (`stages/get_up.yaml`): start lying in a random position (dropped, 1 s to settle), 5 s to get up. Reward per second: body upright (1), body high (2), standing upright, at full height, still and only on the feet (4); small costs for effort and jerky actions. No posture, order or timing is given. In training, 40% of the attempts start half fallen (up to 50 degrees), so that standing is seen from the beginning; every evaluation starts lying down.

**Trial** `get_up_trial1_500k`: 500,000 steps, seed 0, a new network (30 inputs, as for walking), noise that persists. Without learning: 0 of 200 get up, with the standing pose held or with random actions.

**Targets** (`get_up_test.py`, 300 unseen starts, best checkpoint; success = standing for the last second or longer):

1. At least 80% stand up within 5 s; before training: about 0%.
2. At least 60% from each of back, front, left and right.
3. Handing over to the steering policy afterwards: at least 80% of those that stood up still stand 5 s later.

### 8.9 First get-up trial, results: failed

`get_up_trial1_500k`: 507,904 steps in 12.2 min including evaluations, up to 68 °C, no pauses or throttling, at most 430 MiB.

| 300 unseen lying starts | Stood up within 5 s |
|---|---|
| Trained policy (**target 1: 80%**) | **0%, missed** |
| Same network before training | 0% |
| Motors holding the standing pose | 0% |

Target 2 (each side) was missed too; target 3 (hand-over) could not be measured.

**Why.** The new network never experienced standing: the reward for it was 0.000 throughout, even in the attempts that started half fallen. It had no balance, so it stayed up for less than 0.2 s even when started upright. What it learned was to lie using less effort (energy cost down by about 70%) and slightly more upright.

**What this suggests.** The balancing policy, put in the same half-fallen starts, collects that reward from the first moment: up to 5/15/25/35/50 degrees of tilt, 100/97/70/50/23% of the attempts end standing (60 each). So a second trial should start from that policy, with its outputs rescaled to the larger action range, and move the starts from leaning to lying in levels. Not done yet, and not known to work.

**In the simulator** the get-up policy is not used. The hand-over (lie 1 s, get up, continue to the same goal) is written and tested with a stand-in policy, and is switched on by a `get_up:` entry in `configs/simulator.yaml` once a policy works.

### 8.10 Speaking

The robot remarks on what really happens (sent somewhere, arrived, ball kicked, pushed, fallen), in a bubble and aloud. The lines are fixed, not learned. Only a voice installed on the computer is used, never an online one; without one it quacks. The beak movement is decoration, not physics. Button "Voice" or key V.

### 8.11 Second get-up trial, set up before training

`get_up_trial2_500k`: 500,000 steps, seed 0, starting from the balancing policy (`exploration_1500k` best). Changes from trial 1:

1. **It starts with balance.** The policy is converted to the larger action range so that its motor targets stay the same; checked: 82% standing on level 1 before and after.
2. **Its own small noise** (0.09) instead of 0.55. With 0.14 or more, even the balancing policy falls every time.
3. **Six levels** from leaning (20 degrees) through starts that are already falling to lying (85% of starts). It moves up when 60% stand at the end, checked every 25,000 steps.
4. Starts with a leg inside the body are drawn again. The first trial had some of these.

Before training, the converted policy stands at the end of 82/47/20/10/5/2% of the starts of levels 1 to 6 (60 each).

**Targets** (`get_up_test.py`, best checkpoint; its unseen starts now exclude overlaps): as in 8.8, 1. at least 80% of 300 lying starts, 2. at least 60% from each side, 3. at least 80% still standing 5 s after the hand-over. **Sign of progress** if these are missed: at least 60% on level 3, which the starting policy manages in 20%.

### 8.12 Second get-up trial, results: failed

`get_up_trial2_500k`: 507,904 steps in 15.3 min including evaluations, up to 59 °C, no pauses or throttling, at most 464 MiB.

- **Lying starts: 0 of 300** (target 1: 80%, missed; target 2 missed; target 3 not measurable).
- **Sign of progress: missed.** Level 3: 18% (100 starts; 60% wanted, 20% before training). It never left level 2, where 28 to 38% stood at each check.

**Why: two faults in the design.**

1. **Leaning is not a step towards getting up.** From rest, the balancing policy recovers from 15 degrees in 11 of 12 directions, from 25 in 2, from 35 in none. Beyond that the robot has to go down and rise again, which the leaning levels never show it.
2. **The reward for standing was nearly invisible in training:** 0.01 to 0.07 per second out of 4. It asks for nearly still joints, and the exploration noise alone moves them more than that.

**What could work.** The search (`scripts/get_up_search.py`) gives a way up from back, front and side. Put at moments along these ways (3.5 s long), the balancing policy finishes by itself from about the last 1.3 s on (checked every 0.24 s, one way per side), also from leans of 55 to 75 degrees with the body half raised. The usual method for such tasks is to start training near the end of a way up and move the start back towards lying as it succeeds. The policy would still learn all its movements from the reward; only the *starting positions* would come from the search, which a report must say. Not tried yet.

### 8.13 Third get-up trial, set up before training

`get_up_trial3_500k`: 500,000 steps, seed 0, from the balancing policy as in trial 2. Changes:

1. **Working backwards.** `scripts/get_up_search.py` looked for ways up from 28 random lying positions and found 7, each about 2.5 s long (`configs/get_up_ways.npz`; mirrored: 14). Training starts at random moments of these: at most 0.6, 0.9, 1.2, 1.5, 1.9, then 2.6 s before standing (levels 1 to 6), then 30% and 70% of the starts lying anywhere (levels 7, 8). It moves up when 60% stand at the end, checked every 16,384 steps.
2. **The standing reward tolerates the noise of learning** (`still` 6 rad/s instead of 1): a standing robot kept 2% of that factor before, 70% now.

**Only the starting positions come from the search.** The policy is not shown the movements and is not paid for following them. Results must say this.

The starting policy without noise stands at the end of 58/37/30/25/15/12/12/5% of the starts of levels 1 to 8 (60 each).

**Targets**: as in 8.8 (80% of 300 lying starts; 60% from each side; 80% still standing 5 s after the hand-over). **Sign of progress:** at least 60% on level 4, and any lying starts at all. If none of 300 lying starts succeed, getting up is stopped here.

The search with 5 processes at once caused 21 short throttling events (counter 47 to 68); from now on at most 3.

### 8.14 Third get-up trial, results: failed; getting up is stopped

`get_up_trial3_500k`: 507,904 steps in 16.8 min including evaluations, up to 66 °C, no pauses, no new throttling, at most 417 MiB. It reached level 2 after 115,000 steps and stayed there (30 to 45% standing at each check).

| `get_up_test.py`, best checkpoint | After training | Starting policy |
|---|---|---|
| **Lying anywhere, 300 starts (target 1: 80%)** | **0%** | 0% |
| Level 1, at most 0.6 s before standing (100 starts each) | 49% | 56% |
| Level 2, 0.9 s | 31% | 36% |
| Level 3, 1.2 s | 24% | 24% |
| Level 4, 1.5 s (sign of progress: 60%) | 18% | 20% |
| Level 5, 1.9 s | 13% | 14% |
| Level 6, 2.6 s | 8% | 9% |
| Level 7, 30% lying | 4% | 4% |
| Level 8, 70% lying | 1% | 1% |

All targets and the sign of progress were missed. Training did not improve the starting policy on any level: the success there is what the balancing policy already could do. As decided beforehand, no further trial.

**Where it fails.** Level 1 after training, by position at the start: 85% when not down yet, 40% on its back, 10% on its left side, 0% on its right side. The robot has no joint that moves a leg sideways, so from its side it can only get up with momentum. The search itself found a way from only 7 of 28 lying positions within its limits. So the task is possible but needs quick, precisely timed swings, and there are few of them to discover.

**Not known:** whether much longer training, more seeds (each trial used one), larger noise on harder levels, or the 8-joint robot with sideways hips would succeed. Those are future work.

**Kept:** the flexible robot, the stage, the test, the search and the tested hand-over in the simulator, which stays off.

### 8.15 M7: material for the report (no training)

`scripts/report_data.py` repeats the headline tests on the existing checkpoints, with the same unseen episodes, and saves every trial; `scripts/report_figures.py` draws 13 figures (3 are screenshots) and 10 tables from that and the training logs. Everything is in `report/` (not in Git): `RESULTS.html`, `.md` and `.pdf`, `figures/`, `tables/`, `data/`. All runs are unchanged (checked by hash).

- **The repeated tests agree with the results in Sections 7 and 8** (balance, 20 s walks, steering with and without mirror, all get-up levels).
- **New observation:** with the mirror, the few missed points lie almost exactly behind the robot (144 to 180 degrees). At 0.20 m/s, told to go straight, the steering policy still ends about 25 degrees off.
- **Not mentioned before:** `redesign_exploration` and `redesign_capture` ran at 83 to 84 °C on average and reached 91 °C and 88 °C. The first was above the 90 °C limit in one reading; the guard needs 10 s in a row and did not pause. Later runs stayed at or below 72 °C.
- During the evaluation there was one burst of 44 throttling events (counter 68 to 112), at about the time a fourth process ran beside the three; none in the more than 20 minutes after it, at most 74 °C. One more event came during the test suite.
- **Planned but not done:** robust walking (S4), the 8-joint robot. The ablation was done afterwards (7.25).

### 8.16 Side-by-side comparison and guided demo (done 2026-12-27, no training)

**Comparison** (`simulator/comparison.py`): untrained, balancing and walking policies, each in its own physics.
Every round: same start, and the same 0.1 s push in the same world direction 1.5 s later. Whoever has not fallen
5 s after it stayed up. Untrained and walking are asked for 0.10 m/s, balancing to stand.

Stayed up, of 50 rounds each (`scripts/side_by_side.py`, seeds from 400,001; shown on the page):

| Push | Untrained | Balancing | Walking |
|---|---|---|---|
| 2 N, all four sides | 200/200 | 200/200 | 200/200 |
| 3 N forward / backward / left / right | 50 / 0 / 50 / 50 | 48 / 50 / 50 / 50 | 49 / 50 / 26 / 31 |
| 4 N forward / backward / left / right | 0 / 0 / 0 / 1 | 47 / 49 / 46 / 48 | 35 / 16 / 4 / 13 |

- Balancing is clearly better at 4 N. At 2 N there is no difference, so a gentle push shows nothing.
- **At 3 N from the side the walking policy is worse than the untrained one**: more evidence for the forgetting in 8.15.
- These pushes hit a robot that has just started, at one fixed moment. They are not the balance test of 8.15.

**Guided demo** (`simulator/demo.py`, timeline in `configs/simulator.yaml`): 74 s, six chapters. It only sends messages
a user could send; policies and physics run live. Fixed starts make it repeat exactly. The two push rounds use starts
with the most frequent outcome for each robot, one of them showing the walking robot fall. Over 30 other starts the ball
was kicked in all 30 and the robot never fell, neither chasing (25 s) nor walking (14 s). The sentences are written by hand.

### 8.17 Play against the robot (done 2026-12-29, no training)

Two robots in one physics world race for the ball. The user clicks where one walks (or uses the autopilot), the other
always goes for the ball. **The same steering network controls both.** It was not trained for this: it is told only the
direction to its goal and does not notice the other robot. The rules are fixed code, not learned.

- `robot/shared.py`: the usual model twice in one world. Only here can the robots touch each other. A robot moves in it as it does alone (tested).
- `simulator/match.py`: the rules. First robot on its feet to kick the ball gets the point. First to 5 wins. After a fall: new start nearby after 2 s. Nobody gets the ball in 40 s: it is moved.
- `BipedEnv.step` is now split in two (before and after the physics), so that both robots share one physics step. Training and evaluation are unchanged: fixed runs of three trained policies, the get-up task, the 8-joint and the planar robot give exactly the same numbers before and after.

Measured with the autopilot against the opponent (new matches, no user):

| Opponent | Matches | Won by the autopilot | Falls, both robots | Median length |
|---|---|---|---|---|
| Equal, 0.15 m/s | 32 | 18 | 76 (2.4 per match) | 54 s |
| Slower, 0.10 m/s | 16 | 16 | 4 | 45 s |

The falls come mostly from bumping: the policy never met another robot in training.

**The ball rolls by physics (changed 2026-12-29).** In the first version it was put in a new place after each point.
Now it is only moved if nobody gets it in 40 s. What the measurements led to:

- On the usual floor a touched ball rolled 8 to 14 m in 60 s. In the match its rolling friction is higher, like short grass: at 0.4 m/s it rolls 0.8 m.
- The first to kick stayed nearest and won 5:0 in 8 of 10 matches. So the kicker waits until the other robot is as near to the ball (at most 8 s).
- The other robot then walked into the waiting one: about 4 falls per match. Now its target leads around a robot that stands in the way. If both give way while walking, they block each other, so only a standing robot is avoided.
- The robot that starts on the left won 37 of 48 matches, and 36 of 48 with the players swapped. The sides are now drawn by lot. **The advantage of the left side itself remains.**

---

## 9. Milestones and tests

Each milestone ends with a demonstration and your approval.

| # | Deliverable | Acceptance tests |
|---|---|---|
| **M0** Setup | `.venv`, pinned dependencies, test runner | All imports work; PyTorch is the CPU build |
| **M1** Robot | Model and viewer script | Mass = 0.80 kg ± 1%; free fall matches `½gt²`; at rest, foot forces sum to `m·g` ± 2%; each joint moves in the right direction and respects limits; torque never exceeds `τ_max`; results agree with a smaller timestep |
| **M2** Environment | Gymnasium environment and speed benchmark | `check_env` passes; same seed gives same trajectory; every reward term is unit tested; 100k random steps without NaN; steps/s and RAM recorded |
| **M3** PPO pipeline | Train, save, resume, evaluate | Short run improves; reloaded policy gives identical actions |
| **M4** Balance | S0 and S1 policies | Section 7.3 tests; push-recovery curve against zero-action |
| **M5** Walking | Planar test, then S2 and S3 in 3D | Walking criteria below |
| **M6** Simulator | Three.js interface | Real-time at 50 Hz; ≥ 30 FPS; matches offline evaluation from the same seed |
| **M7** Results | S4, plots, ablation, README | Results reproducible from saved configurations |

**Walking criteria** (100 episodes with unseen seeds, no exploration noise):

- ≥ 80% survive the full 20 s
- Mean speed within 30% of a 0.2 m/s command
- Both feet repeatedly leave the ground and land, in alternation
- Left/right stance time differs by less than 25%
- Foot slip is small compared with distance travelled

**Scientific method:**

- Baselines: zero action, random actions, untrained network
- At least 3 training seeds for headline results, showing the mean and the spread
- Report failures and falls, not only the best video
- Watch rendered rollouts at every stage, because reward can rise while behaviour is wrong

---

## 10. Risks

### 8 GB RAM

| Risk | Mitigation |
|---|---|
| Worker processes add ~170 MiB each (measured) | Use 4 sequential environments: 348 MiB in total |
| Chrome currently uses much of the RAM | Close it while training; do not run the simulator at the same time |
| Swapping silently slows training | Log RAM and swap; stop if swap use keeps growing |
| Logs and checkpoints accumulate | Save every ~500k steps; keep the best and the last few |

PPO's own data is small: 8192 samples × 30 values × 4 bytes ≈ 1 MB. The processes use the memory, not the algorithm.

### CPU-only training

| Risk | Mitigation |
|---|---|
| Too few samples for a good gait | Small network, small task, position control, curriculum |
| Laptop overheats and slows | Benchmark for 10 minutes, not 10 seconds; stay plugged in with good airflow |
| Worker and PyTorch threads compete | One thread per worker; benchmark the learner's thread count |
| Slow experiments discourage tuning | Test changes on short runs first; run long jobs overnight |
| Long run interrupted | Checkpoints and resume from M3 onward |

### Project

| Risk | Likelihood | Mitigation |
|---|---|---|
| 6-joint robot cannot walk stably in 3D | **High** | Fixed budget, then hip roll (Section 4.2) |
| Reward exploitation | High | Per-term logs, video checks, exploit table |
| Policy exploits simulator errors | Medium | Realistic torque limits; timestep check in M1 |
| Results vary by seed | Medium | At least 3 seeds |
| Too much time spent on the UI | Medium | UI begins only after a policy walks |

**Minimum successful result:** a policy that demonstrably balances under pushes, plus learned planar walking, shown in the simulator and clearly labelled.
**Target result:** free 3D forward walking that meets the Section 9 criteria.

---

## 11. Proposed dependencies (not installed)

| Package | Use |
|---|---|
| `mujoco`, `gymnasium`, `numpy` | Physics and environment |
| `torch` (CPU build), `stable-baselines3` | Training |
| `matplotlib`, `tensorboard`, `pyyaml`, `psutil` | Plots, logs, configuration, resource monitoring |
| `pytest` | Tests |
| `aiohttp` | Web server and WebSocket (M6 only) |
| Three.js | Local file, no npm (M6 only) |

---

## 12. Approval requested (both items approved 2026-12-25)

1. **Lateral balance:** accept the A → B → C approach in Section 4.2? The alternative is to start with 8 joints, which departs from the original specification but is the faster route to 3D walking.
2. **M0 and M1:** create the virtual environment, install the dependencies for training and testing, then build and verify the robot model.
