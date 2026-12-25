"""Logging, checkpoints and periodic evaluation during PPO training."""
import csv
import resource
import time
from functools import partial
from pathlib import Path

import numpy as np
import psutil
import torch
from stable_baselines3.common.callbacks import BaseCallback

from .. import runs
from ..evaluation.evaluate import (
    VALIDATION_SEED, policy_controller, run_episodes, summarize, zero_controller)
from ..evaluation.push_test import DIRECTIONS, push_test
from .guard import ResourceGuard, cpu_temperature

STRONG_PUSHES = dict(forces=(3.0, 3.5, 4.0), starts=8,
                     directions=(DIRECTIONS.index("forward"), DIRECTIONS.index("backward")),
                     first_seed=50_000)


def peak_memory_mib() -> float:
    """Highest resident memory of this process so far (Linux reports KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class CsvLog:
    """Append-only CSV that survives resuming."""

    def __init__(self, path: Path, resume_step: int):
        self.path = path
        if path.exists():
            # Drop rows written after the checkpoint that training resumes from.
            with path.open(newline="") as f:
                rows = [r for r in csv.DictReader(f) if int(r["steps"]) <= resume_step]
            path.unlink()
            for row in rows:
                self.write(row)

    def write(self, row: dict):
        columns = None
        if self.path.exists():
            # Keep an existing file's columns, even if this version logs others.
            with self.path.open(newline="") as f:
                columns = next(csv.reader(f))
        with self.path.open("a", newline="") as f:
            writer = csv.DictWriter(f, columns or row.keys(), extrasaction="ignore")
            if columns is None:
                writer.writeheader()
            writer.writerow(row)


class RunCallback(BaseCallback):
    """Writes one progress row per PPO update; saves and evaluates on schedule.

    SB3 alternates "collect samples" and "learn from them". This class acts when
    a learning phase has just finished, so saved models are always complete.
    """

    def __init__(self, folder: Path, config: dict):
        super().__init__()
        self.folder, self.config, self.ppo = folder, config, config["ppo"]

    def _on_training_start(self):
        step = self.model.num_timesteps
        self.progress = CsvLog(self.folder / "progress.csv", step)
        self.evaluations = CsvLog(self.folder / "evaluations.csv", step)
        self.push_log = CsvLog(self.folder / "push_validation.csv", step)
        self.guard = ResourceGuard(self.ppo["guard"], self._report)
        self.stop_reason = None
        self.holding_still = push_test(self.config, {"zero": zero_controller}, **STRONG_PUSHES)["zero"]
        self.best_survival = self.best_recovery = -np.inf
        self.last_progress = step
        validated = self._replay_validation()
        self.last_save = self.last_eval = step
        self.best = -np.inf
        if self.evaluations.path.exists():
            with self.evaluations.path.open(newline="") as f:
                self.best = max((float(r["reward"]) for r in csv.DictReader(f)), default=-np.inf)
        self.process = psutil.Process()
        self.process.cpu_percent()   # starts the measurement
        self.collected_at = None   # set while an update awaits its progress row
        if step == 0:
            self._save()
            self._evaluate()
        elif self.ppo["early_stopping"]["patience"] and step not in validated:
            self._evaluate()   # the reference that further training must beat

    def _on_rollout_start(self):
        self._after_update()
        self.episodes, self.terms, self.samples = [], {}, 0
        self.started_at = time.perf_counter()

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            self.samples += 1
            for name, value in info["reward_terms"].items():
                self.terms[name] = self.terms.get(name, 0.0) + value
            if done:
                self.episodes.append((info["episode"]["r"], info["episode"]["l"],
                                      info["fall_reason"] is None))
        self.stop_reason = self.stop_reason or self.guard.check()
        if self.stop_reason:
            self._report(f"STOPPING: {self.stop_reason}")
            return False
        return True

    def _report(self, message):
        line = f"{self.model.num_timesteps:>10,} steps  {message}"
        print(line, flush=True)
        with (self.folder / "events.log").open("a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {line}\n")

    def _on_rollout_end(self):
        # Copied now, because SB3 empties the buffer before the progress row is written.
        buffer = self.model.rollout_buffer.observations
        self.visited = buffer[::16].reshape(-1, buffer.shape[-1]).copy()
        self.collected_at = time.perf_counter()

    def _on_training_end(self):
        self._after_update()
        if self.last_save != self.model.num_timesteps:
            self._save()
        if self.last_eval != self.model.num_timesteps:
            self._evaluate()

    # -- after each learning phase ------------------------------------------
    def _after_update(self):
        if self.collected_at is None:
            return
        now, step = time.perf_counter(), self.model.num_timesteps
        train = self.logger.name_to_value
        reward, length, survived = (np.mean(self.episodes, axis=0) if self.episodes
                                    else (np.nan,) * 3)
        row = {
            "steps": step, "episodes": len(self.episodes),
            "reward": reward, "episode_seconds": length * self.training_env.get_attr("dt")[0],
            "survival": survived,
            "steps_per_second": self.samples / (now - self.started_at),
            "collect_seconds": self.collected_at - self.started_at,
            "learn_seconds": now - self.collected_at,
            "memory_mib": self.process.memory_info().rss / 2**20,
            "peak_memory_mib": peak_memory_mib(),
            "swap_used_mib": psutil.swap_memory().used / 2**20,
            "cpu_percent": self.process.cpu_percent(),   # 100 = one full core
            "cpu_temperature": cpu_temperature(),
            "available_mib": psutil.virtual_memory().available / 2**20,
            "action_std": self._action_std(),
            "approx_kl": train.get("train/approx_kl", np.nan),
            "value_loss": train.get("train/value_loss", np.nan),
            "explained_variance": train.get("train/explained_variance", np.nan),
        }
        # Average weighted reward per simulated second, term by term.
        dt = self.training_env.get_attr("dt")[0]
        row |= {f"term/{k}": v / self.samples / dt for k, v in self.terms.items()}
        row = {k: v if isinstance(v, int) else round(float(v), 5) for k, v in row.items()}
        self.progress.write(row)
        for key, value in row.items():
            if key != "steps":
                self.logger.record(key if "/" in key else f"run/{key}", value)
        self.collected_at = None
        print(f"{step:>10,} steps  reward {row['reward']:7.2f}  episode {row['episode_seconds']:5.2f} s  "
              f"survival {row['survival']:4.0%}  std {row['action_std']:.3f}  "
              f"{row['steps_per_second']:,.0f} steps/s  {row['memory_mib']:.0f} MiB  {row['cpu_temperature']:.0f} C", flush=True)

        if step - self.last_save >= self.ppo["checkpoint_every"]:
            self._save()
        if step - self.last_eval >= self.ppo["eval_every"]:
            self._evaluate()

    def _action_std(self):
        """Exploration noise at states from the latest rollout (it may depend on the state)."""
        with torch.no_grad():
            distribution = self.model.policy.get_distribution(torch.as_tensor(self.visited))
        return float(distribution.distribution.stddev.mean())

    def _save(self):
        step = self.model.num_timesteps
        runs.save_model(self.model, runs.checkpoint_path(self.folder, step))
        self.last_save = step
        trained = [p for p in runs.checkpoints(self.folder) if runs.checkpoint_step(p) > 0]
        for old in trained[:-self.ppo["keep_checkpoints"]]:
            old.unlink()

    def _evaluate(self):
        step = self.model.num_timesteps
        summary = summarize(run_episodes(partial(runs.make_env, self.config),
                                         policy_controller(self.model),
                                         self.ppo["eval_episodes"], VALIDATION_SEED))
        self.evaluations.write({"steps": step} | {
            k: summary[k] for k in ("episodes", "survival", "seconds", "reward", "speed", "command")})
        self.last_eval = step
        if summary["reward"] > self.best:
            self.best = summary["reward"]
            runs.save_model(self.model, self.folder / "checkpoints" / "best.zip")
        print(f"{step:>10,} steps  EVALUATION without noise: reward {summary['reward']:.2f}, "
              f"episode {summary['seconds']:.2f} s, survival {summary['survival']:.0%}", flush=True)

        recovered = push_test(self.config, {"policy": policy_controller(self.model)},
                              **STRONG_PUSHES)["policy"]
        shape = (len(STRONG_PUSHES["forces"]), 2, STRONG_PUSHES["starts"])
        row, text = {"steps": step}, []
        for name, ok in (("policy", recovered), ("holding_still", self.holding_still)):
            rates = ok.reshape(shape).mean(axis=2)
            for d, direction in enumerate(("forward", "backward")):
                row |= {f"{name}/{direction}_{f:g}N": float(rates[i, d])
                        for i, f in enumerate(STRONG_PUSHES["forces"])}
                text.append(f"{name} {direction} " + "/".join(f"{r:.0%}" for r in rates[:, d]))
        self.push_log.write(row)
        print(f"{step:>10,} steps  3/3.5/4 N pushes, no noise: " + ", ".join(text), flush=True)

        self._judge_progress(step, summary["survival"], float(recovered.mean()))
        rule = self.ppo["early_stopping"]
        if rule["patience"] and step - self.last_progress >= rule["patience"]:
            self.stop_reason = f"no validation progress for {step - self.last_progress:,} steps"

    def _judge_progress(self, step, survival, recovery):
        """Progress means clearly better survival, or more recovered strong pushes."""
        gain = self.ppo["early_stopping"]["min_survival_gain"]
        if survival >= self.best_survival + gain or recovery > self.best_recovery + 1e-9:
            self.last_progress = step
        self.best_survival = max(self.best_survival, survival)
        self.best_recovery = max(self.best_recovery, recovery)

    def _replay_validation(self) -> set[int]:
        """Restore the early-stopping state from the logs, so that resuming does
        not reset the standard that training has to beat. Returns the steps found."""
        if not (self.evaluations.path.exists() and self.push_log.path.exists()):
            return set()
        with self.evaluations.path.open(newline="") as f:
            survival = {int(r["steps"]): float(r["survival"]) for r in csv.DictReader(f)}
        with self.push_log.path.open(newline="") as f:
            recovery = {int(r["steps"]): np.mean([float(v) for k, v in r.items()
                                                  if k.startswith("policy/")])
                        for r in csv.DictReader(f)}
        steps = sorted(survival.keys() & recovery.keys())
        for step in steps:
            self._judge_progress(step, survival[step], float(recovery[step]))
        return set(steps)
