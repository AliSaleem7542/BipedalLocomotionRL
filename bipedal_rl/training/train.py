"""Train a policy with PPO, on the CPU.

    python -m bipedal_rl.training.train --stage balance --steps 1000000 --name balance_1
    python -m bipedal_rl.training.train --resume runs/balance_1 --steps 1000000

    python -m bipedal_rl.training.train --stage first_steps --steps 500000 --name walk_1 \\
        --init-from runs/balance_1 --settings configs/ppo_walk.yaml

--init-from starts a new run from another run's policy, which is only read.
Add --copy-to NAME when resuming to continue in a copy and keep the original run
untouched. Training pauses when the CPU overheats (configs/ppo.yaml, guard).

--steps is the number of additional steps, rounded up to whole PPO updates of
8192. Ctrl+C stops safely: the last completed update is saved and can be resumed.
"""
import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import LinearSchedule
from stable_baselines3.common.vec_env import DummyVecEnv

from .. import runs
from ..envs.config import CONFIG_DIR, merge, stage_names
from ..evaluation.evaluate import policy_controller, run_episodes
from ..robot.config import without_ranges
from .callbacks import CsvLog, RunCallback, peak_memory_mib
from .guard import cpu_temperature, wait_until_cool


def load_ppo_config(**overrides) -> dict:
    return merge(yaml.safe_load((CONFIG_DIR / "ppo.yaml").read_text()), overrides)


def _vec_env(config):
    return DummyVecEnv([lambda: Monitor(runs.make_env(config))] * config["ppo"]["envs"])


def measure_action_std(model, make_env, episodes=10, first_seed=39_000) -> float:
    """Mean exploration noise at the states the policy visits while exploring."""
    visited, policy = [], policy_controller(model, noise=True)

    def record(obs, n):
        visited.append(obs.copy())
        return policy(obs, n)

    run_episodes(make_env, record, episodes, first_seed)
    with torch.no_grad():
        distribution = model.policy.get_distribution(torch.as_tensor(np.concatenate(visited)))
    return float(distribution.distribution.stddev.mean())


def with_new_inputs(weights: dict, wanted: dict) -> dict:
    """Weights for networks that get extra inputs at the end of the observation. The
    new inputs start with zero weight, so at first the policy acts exactly as before."""
    result = dict(weights)
    for name in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
        old = weights[name]
        extra = wanted[name].shape[1] - old.shape[1]
        if extra < 0:
            raise ValueError("the starting policy has more inputs than this stage")
        result[name] = torch.cat([old, torch.zeros(old.shape[0], extra)], dim=1)
    return result


def with_action_scale(weights: dict, ratio: np.ndarray) -> dict:
    """The same policy for actions that move the joints `1 / ratio` times as far: the
    motor targets, the noise on them and what the network makes of its last action stay
    as they were. `ratio` has one number per joint, old scale / new scale."""
    result, ratio = dict(weights), torch.as_tensor(ratio, dtype=torch.float32)
    n = len(ratio)
    result["action_net.weight"] = weights["action_net.weight"] * ratio[:, None]
    result["action_net.bias"] = weights["action_net.bias"] * ratio
    # State-dependent noise has one row per hidden unit, plain noise only one number per joint.
    result["log_std"] = weights["log_std"] + torch.log(ratio)
    last_action = slice(10 + 2 * n, 10 + 3 * n)          # see envs/biped_env.py
    for name in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
        result[name] = weights[name].clone()
        result[name][:, last_action] /= ratio
    return result


def start_from(model: PPO, config: dict):
    """Copy another run's networks into a new model, with a fresh optimiser."""
    path = runs.ROOT / config["init"]["checkpoint"]
    if runs.file_hash(path) != config["init"]["sha256"]:
        raise ValueError(f"{path} has changed since this run was created")
    source = PPO.load(path, device="cpu")
    if source.use_sde != model.use_sde:
        raise ValueError("the starting policy uses the other exploration method; check --sde")
    weights = with_new_inputs(source.policy.state_dict(), model.policy.state_dict())
    old = runs.make_env(runs.load_run(path.parents[1]))._action_scale
    new = runs.make_env(config)._action_scale
    if not np.array_equal(old, new):
        weights = with_action_scale(weights, old / new)
    model.policy.load_state_dict(weights)
    target = config["ppo"]["initial_action_std"]
    if target:
        # Training has made the noise too small to try anything new. It is
        # proportional to exp(log_std), so one common shift sets its mean level;
        # the second pass allows for the states that the new noise leads to.
        for _ in range(2):
            measured = measure_action_std(model, lambda: runs.make_env(config))
            model.policy.log_std.data += math.log(target / measured)
        print(f"exploration noise reset to an action std of {target}")


def new_model(config) -> PPO:
    p = config["ppo"]
    layers, sde = list(p["hidden_layers"]), p["sde"]
    rate, final = p["learning_rate"], p["learning_rate_final"]
    model = PPO(
        "MlpPolicy", _vec_env(config), device="cpu", seed=config["seed"],
        n_steps=p["steps_per_env"], batch_size=p["minibatch"], n_epochs=p["epochs"],
        learning_rate=LinearSchedule(rate, final, 1.0) if final else rate, target_kl=p["target_kl"], gamma=p["gamma"],
        gae_lambda=p["gae_lambda"], clip_range=p["clip_range"], ent_coef=p["entropy_coef"],
        use_sde=sde["enabled"], sde_sample_freq=sde["hold_steps"] if sde["enabled"] else -1,
        policy_kwargs={"net_arch": {"pi": layers, "vf": layers},
                       "log_std_init": sde["log_std_init"] if sde["enabled"] else p["log_std_init"]})
    if "init" in config:
        start_from(model, config)
    return model


def resume_model(folder: Path, config) -> PPO:
    """Latest checkpoint, including the optimiser state."""
    model = PPO.load(runs.find_checkpoint(folder), env=_vec_env(config), device="cpu")
    # Loading re-applies the original seed. Move on, or the resumed run would
    # replay the same random episodes from the beginning.
    model.set_random_seed(config["seed"] + model.num_timesteps)
    if config["ppo"]["learning_rate_final"]:   # the decay has run its course
        model.learning_rate = config["ppo"]["learning_rate_final"]
        model._setup_lr_schedule()
    return model


def train(folder: Path, config: dict, steps: int, *, resume=False) -> PPO:
    torch.set_num_threads(config["ppo"]["torch_threads"])
    model = resume_model(folder, config) if resume else new_model(config)
    model.set_logger(configure(str(folder / "tensorboard"), ["tensorboard"]))
    callback = RunCallback(folder, config)
    first, start = model.num_timesteps, time.perf_counter()
    try:
        model.learn(steps, callback=callback, reset_num_timesteps=not resume)
    except KeyboardInterrupt:
        # Progress since the last scheduled checkpoint is still in memory. If the
        # interruption hit mid-update, the weights are usable all the same.
        runs.save_model(model, runs.checkpoint_path(folder, model.num_timesteps))
        print("\ninterrupted; state saved")
    finally:
        model.get_env().close()
    seconds = time.perf_counter() - start
    done = model.num_timesteps - first
    CsvLog(folder / "sessions.csv", first).write({
        "steps": model.num_timesteps, "new_steps": done, "seconds": round(seconds, 1),
        "steps_per_second": round(done / seconds, 1), "peak_memory_mib": round(peak_memory_mib(), 1)})
    print(f"peak CPU temperature {callback.guard.peak:.0f} C, {callback.guard.pauses} thermal pauses")
    print(f"{done:,} steps in {seconds:.1f} s ({done / seconds:,.0f} steps/s including evaluation), "
          f"peak memory {peak_memory_mib():.0f} MiB\n"
          f"saved {runs.find_checkpoint(folder)}")
    return model


def copy_run(source: Path, name: str) -> Path:
    """Copy a run to continue it elsewhere. Validation starts afresh in the copy,
    because its settings may differ from the original's."""
    folder = runs.RUNS_DIR / name
    shutil.copytree(source, folder, ignore=shutil.ignore_patterns(
        "evaluations.csv", "push_validation.csv", "events.log", "best.zip", "*.png", "push_test.csv"))
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--resume", type=Path, metavar="RUN", help="continue this run folder")
    parser.add_argument("--copy-to", metavar="NAME", help="with --resume: continue in a copy")
    parser.add_argument("--eval-every", type=int, help="steps between evaluations")
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--patience", type=int, help="stop after this many steps without progress")
    parser.add_argument("--cool-below", type=float, help="wait for this CPU temperature (C) first")
    new = parser.add_argument_group("new run")
    new.add_argument("--stage", choices=stage_names())
    new.add_argument("--name", help="run folder name (default: stage and time)")
    new.add_argument("--seed", type=int, default=0)
    new.add_argument("--hip-roll", action="store_true", help="8-joint robot")
    new.add_argument("--sde", action="store_true", help="exploration noise that persists for 0.1 s")
    new.add_argument("--init-from", type=Path, metavar="RUN", help="start from this run's policy")
    new.add_argument("--init-checkpoint", default="best", help="best (default), latest or a step")
    new.add_argument("--start-level", type=int, help="curriculum level to start with (default 1)")
    new.add_argument("--settings", type=Path, help="YAML file with changes to configs/ppo.yaml")
    new.add_argument("--flexible", action="store_true", help="joints that bend further, for getting up")
    new.add_argument("--planar", action="store_true", help="sideways motion locked")
    args = parser.parse_args()

    if args.resume:
        if (args.stage or args.name or args.hip_roll or args.planar or args.flexible or args.seed or args.sde
                or args.init_from or args.settings or args.start_level):
            parser.error("--resume keeps the run's own settings; it cannot be combined with new-run options")
        folder = args.resume
        if args.copy_to:
            folder = copy_run(folder, args.copy_to)
        config = runs.load_run(folder)
    else:
        if not args.stage:
            parser.error("give --stage for a new run, or --resume")
        folder = runs.RUNS_DIR / (args.name or f"{args.stage}_{time.strftime('%Y%m%d_%H%M%S')}")
        if folder.exists():
            parser.error(f"{folder} already exists; choose another --name or use --resume")
        ppo = load_ppo_config(**(yaml.safe_load(args.settings.read_text()) if args.settings else {}))
        ppo["sde"]["enabled"] |= args.sde
        init = None
        if args.init_from:
            source = runs.load_run(args.init_from)
            checkpoint = runs.find_checkpoint(args.init_from, args.init_checkpoint).resolve()
            # The networks and their exploration method must match to be copied.
            ppo["sde"], ppo["hidden_layers"] = source["ppo"]["sde"], source["ppo"]["hidden_layers"]
            init = {"checkpoint": str(checkpoint.relative_to(runs.ROOT)),
                    "sha256": runs.file_hash(checkpoint)}
        config = runs.create_run(folder, args.stage, ppo, args.seed,
                                 hip_roll=args.hip_roll, planar=args.planar,
                                 flexible=args.flexible)
        if args.start_level:
            count = len(config["env"]["curriculum"]["levels"])
            if not 1 <= args.start_level <= count:
                parser.error(f"--start-level must be between 1 and {count} for this stage")
            config["env"]["curriculum"]["start_level"] = args.start_level
        if init:
            if without_ranges(config["robot"]) != without_ranges(source["robot"]):
                parser.error("the starting policy was trained on a different robot")
            config["init"] = init
    # Monitoring only: nothing here changes what or how the policy learns.
    if args.eval_every:
        config["ppo"]["eval_every"] = args.eval_every
    if args.eval_episodes:
        config["ppo"]["eval_episodes"] = args.eval_episodes
    if args.patience is not None:
        config["ppo"]["early_stopping"]["patience"] = args.patience
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    if args.cool_below:
        print(f"CPU at {cpu_temperature():.0f} C; waiting for {args.cool_below:.0f} C", flush=True)
        if not wait_until_cool(args.cool_below):
            parser.error("the CPU did not cool down; nothing was started")
    print(f"run {folder}  stage {config['stage']}  {config['ppo']['envs']} environments")
    train(folder, config, args.steps, resume=bool(args.resume))


if __name__ == "__main__":
    main()
