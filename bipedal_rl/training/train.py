"""Train a policy with PPO, on the CPU.

    python -m bipedal_rl.training.train --stage balance --steps 1000000 --name balance_1
    python -m bipedal_rl.training.train --resume runs/balance_1 --steps 1000000

--steps is the number of additional steps, rounded up to whole PPO updates of
8192. Ctrl+C stops safely: the last completed update is saved and can be resumed.
"""
import argparse
import time
from pathlib import Path

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .. import runs
from ..envs.config import CONFIG_DIR, merge, stage_names
from .callbacks import CsvLog, RunCallback, peak_memory_mib


def load_ppo_config(**overrides) -> dict:
    return merge(yaml.safe_load((CONFIG_DIR / "ppo.yaml").read_text()), overrides)


def _vec_env(config):
    return DummyVecEnv([lambda: Monitor(runs.make_env(config))] * config["ppo"]["envs"])


def new_model(config) -> PPO:
    p = config["ppo"]
    layers, sde = list(p["hidden_layers"]), p["sde"]
    return PPO(
        "MlpPolicy", _vec_env(config), device="cpu", seed=config["seed"],
        n_steps=p["steps_per_env"], batch_size=p["minibatch"], n_epochs=p["epochs"],
        learning_rate=p["learning_rate"], target_kl=p["target_kl"], gamma=p["gamma"],
        gae_lambda=p["gae_lambda"], clip_range=p["clip_range"], ent_coef=p["entropy_coef"],
        use_sde=sde["enabled"], sde_sample_freq=sde["hold_steps"] if sde["enabled"] else -1,
        policy_kwargs={"net_arch": {"pi": layers, "vf": layers},
                       "log_std_init": sde["log_std_init"] if sde["enabled"] else p["log_std_init"]})


def resume_model(folder: Path, config) -> PPO:
    """Latest checkpoint, including the optimiser state."""
    model = PPO.load(runs.find_checkpoint(folder), env=_vec_env(config), device="cpu")
    # Loading re-applies the original seed. Move on, or the resumed run would
    # replay the same random episodes from the beginning.
    model.set_random_seed(config["seed"] + model.num_timesteps)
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
    print(f"{done:,} steps in {seconds:.1f} s ({done / seconds:,.0f} steps/s including evaluation), "
          f"peak memory {peak_memory_mib():.0f} MiB\n"
          f"saved {runs.find_checkpoint(folder)}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--resume", type=Path, metavar="RUN", help="continue this run folder")
    new = parser.add_argument_group("new run")
    new.add_argument("--stage", choices=stage_names())
    new.add_argument("--name", help="run folder name (default: stage and time)")
    new.add_argument("--seed", type=int, default=0)
    new.add_argument("--hip-roll", action="store_true", help="8-joint robot")
    new.add_argument("--sde", action="store_true", help="exploration noise that persists for 0.1 s")
    new.add_argument("--planar", action="store_true", help="sideways motion locked")
    args = parser.parse_args()

    if args.resume:
        if args.stage or args.name or args.hip_roll or args.planar or args.seed or args.sde:
            parser.error("--resume keeps the run's own settings; give only --steps")
        folder, config = args.resume, runs.load_run(args.resume)
    else:
        if not args.stage:
            parser.error("give --stage for a new run, or --resume")
        folder = runs.RUNS_DIR / (args.name or f"{args.stage}_{time.strftime('%Y%m%d_%H%M%S')}")
        if folder.exists():
            parser.error(f"{folder} already exists; choose another --name or use --resume")
        ppo = load_ppo_config(sde={"enabled": args.sde})
        config = runs.create_run(folder, args.stage, ppo, args.seed,
                                 hip_roll=args.hip_roll, planar=args.planar)
    print(f"run {folder}  stage {config['stage']}  {config['ppo']['envs']} environments")
    train(folder, config, args.steps, resume=bool(args.resume))


if __name__ == "__main__":
    main()
