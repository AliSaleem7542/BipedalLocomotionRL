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
from ..envs import BipedEnv
from ..envs.config import merge
from ..evaluation.gait import summarize_gait
from ..evaluation.push_test import DIRECTIONS, push_test
from .guard import ResourceGuard, cpu_temperature

PUSH_VALIDATION = dict(starts=8, first_seed=50_000)
LEVEL_SEED = 60_000   # episodes that decide on curriculum promotion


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
        self.holding_still = self._push_validation(zero_controller)
        self._start_curriculum(step)
        self._freeze_actor(step < self.ppo["critic_warmup_steps"])
        self.best_survival = self.best_recovery = -np.inf
        self.last_progress = step
        validated = self._replay_validation()
        self.last_save = self.last_eval = step
        self.best = -np.inf
        if self.evaluations.path.exists():
            with self.evaluations.path.open(newline="") as f:
                self.best = max((float(r.get("score") or r.get(f"final_level_{self.config['env']['curriculum']['select_by']}") or r["reward"])
                                 for r in csv.DictReader(f)), default=-np.inf)
        self.process = psutil.Process()
        self.process.cpu_percent()   # starts the measurement
        self.collected_at = None   # set while an update awaits its progress row
        if step == 0:
            self._save()
            self._evaluate()
            while self.level != getattr(self, "_judged_level", self.level):
                self._judge_level(step)   # skip every level the starting policy masters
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
            "learning_rate": train.get("train/learning_rate", np.nan),
            "level": self.level + 1,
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

        if self.actor_frozen and step >= self.ppo["critic_warmup_steps"]:
            self._freeze_actor(False)
            self._report("critic warm-up finished; the policy now learns too")
        if step - self.last_save >= self.ppo["checkpoint_every"]:
            self._save()
        if step - self.last_eval >= self.ppo["eval_every"]:
            self._evaluate()

    def _freeze_actor(self, frozen):
        """While frozen, only the critic learns: gradients from a critic that does
        not know the new reward yet could destroy the policy we start from."""
        policy = self.model.policy
        for p in (*policy.mlp_extractor.policy_net.parameters(),
                  *policy.action_net.parameters(), policy.log_std):
            p.requires_grad_(not frozen)
        self.actor_frozen = frozen

    # -- curriculum ---------------------------------------------------------
    def _start_curriculum(self, step):
        self.curriculum = self.config["env"]["curriculum"]
        self.level_log = CsvLog(self.folder / "curriculum.csv", step)
        self.level = self.curriculum["start_level"] - 1
        if self.level_log.path.exists():
            with self.level_log.path.open(newline="") as f:
                promoted = [r["promoted"] == "True" for r in csv.DictReader(f)]
            self.level += sum(promoted)
        if self.curriculum["levels"]:
            self.training_env.env_method("set_level", self.curriculum["levels"][self.level])
        elif self.curriculum["training"]:
            self.training_env.env_method("set_level", self.curriculum["training"])

    def _judge_level(self, step):
        """Move to the next level once the current one is mastered without noise."""
        rule, self._judged_level = self.curriculum, self.level
        results = self._run_level(self.level, rule["episodes"], LEVEL_SEED)
        if not self.config["env"]["end_on_fall"]:
            self._judge_get_up(step, summarize(results)["stood"])
            return
        summary = summarize(results) | summarize_gait(results)
        walked = [r for r in results if r["command"] > 0]
        reached = 10 * sum(r["reached"] for r in walked) / sum(r["seconds"] for r in walked)
        mastered = bool(summary["survival"] >= rule["min_survival"]
                        and summary["speed_ratio"] >= rule["min_speed_ratio"]
                        and summary["steps_per_10s"] >= rule["min_steps"]
                        and summary["alternation"] >= rule["min_alternation"]
                        and reached >= rule["min_reached"])
        promoted = mastered and self.level + 1 < len(rule["levels"])
        self.level_log.write({"steps": step, "level": self.level + 1, "mastered": mastered,
                              "promoted": promoted} | {k: round(summary[k], 4) for k in (
                                  "survival", "speed_ratio", "steps_per_10s", "alternation")} | {"reached_per_10s": round(reached, 4)})
        self._report(f"LEVEL {self.level + 1}: survival {summary['survival']:.0%}, "
                     f"speed {summary['speed_ratio']:.0%} of command, "
                     f"{summary['steps_per_10s']:.1f} forward steps per 10 s, "
                     f"{summary['alternation']:.0%} alternating, {reached:.2f} points per 10 s"
                     + (f" -> promoted to level {self.level + 2}" if promoted else
                        " -> mastered" if mastered else ""))
        if promoted:
            self.level += 1
            self.training_env.env_method("set_level", rule["levels"][self.level])

    def _judge_get_up(self, step, stood):
        rule = self.curriculum
        mastered = stood >= rule["min_stood"]
        promoted = mastered and self.level + 1 < len(rule["levels"])
        self.level_log.write({"steps": step, "level": self.level + 1, "mastered": mastered,
                              "promoted": promoted, "stood": round(stood, 4)})
        self._report(f"LEVEL {self.level + 1}: {stood:.0%} standing at the end"
                     + (f" -> promoted to level {self.level + 2}" if promoted else ""))
        if promoted:
            self.level += 1
            self.training_env.env_method("set_level", rule["levels"][self.level])

    def _run_level(self, level, episodes, first_seed):
        settings = merge(self.config["env"], self.curriculum["levels"][level])
        return run_episodes(lambda: BipedEnv(config=settings, robot_config=self.config["robot"]),
                            policy_controller(self.model), episodes, first_seed, gait=True)

    def _push_validation(self, controller):
        """Recovered share per force (rows) and direction (columns)."""
        rule = self.ppo["push_validation"]
        if not rule["forces"]:
            return np.zeros((0, len(rule["directions"])))
        command = self.config["env"]["command"]["speed"][1] if rule["walking"] else 0.0
        ok = push_test(self.config, {"it": controller}, forces=rule["forces"], command=command,
                       directions=[DIRECTIONS.index(d) for d in rule["directions"]],
                       **PUSH_VALIDATION)["it"]
        return ok.reshape(len(rule["forces"]), len(rule["directions"]), -1).mean(axis=2)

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
        walking = self.config["env"]["command"]["speed"][1] > 0
        results = run_episodes(partial(runs.make_env, self.config), policy_controller(self.model),
                               self.ppo["eval_episodes"], VALIDATION_SEED, gait=walking)
        summary, gait = summarize(results), summarize_gait(results)
        score, final = summary["reward"], {}
        if not self.config["env"]["end_on_fall"]:
            # Getting up: how often it ends up standing decides, the reward only breaks ties.
            # Then the level it had reached.
            score = 1000 * summary["stood"] + 100 * self.level + summary["reward"]
            final = {"stood": summary["stood"], "score": score}
        elif self.curriculum["levels"]:
            # The best checkpoint is the one that does best on the hardest level,
            # which needs every skill, not on the easy fixed task.
            hardest = summarize(self._run_level(-1, self.ppo["eval_episodes"], VALIDATION_SEED))
            score = hardest[self.curriculum["select_by"]]
            final = {"final_level_reward": hardest["reward"], "final_level_survival": hardest["survival"],
                     "final_level_reached": hardest["reached"]}
        self.evaluations.write({"steps": step} | {
            k: summary[k] for k in ("episodes", "survival", "seconds", "reward", "speed", "command")} | gait | final)
        self.last_eval = step
        if score > self.best:
            self.best = score
            runs.save_model(self.model, self.folder / "checkpoints" / "best.zip")
        print(f"{step:>10,} steps  EVALUATION without noise: reward {summary['reward']:.2f}, "
              f"episode {summary['seconds']:.2f} s, survival {summary['survival']:.0%}"
              + (f", speed {gait['walk_speed']:+.3f} m/s, {gait['steps_per_10s']:.1f} forward steps "
                 f"per 10 s, {gait['alternation']:.0%} alternating" if gait else "")
              + (f"; hardest level: reward {final['final_level_reward']:.2f}, "
                 f"survival {final['final_level_survival']:.0%}, {final['final_level_reached']:.2f} points per episode"
                 if "final_level_reward" in final else "")
              + (f"; standing at the end {final['stood']:.0%}" if "stood" in final else ""), flush=True)

        recovered, rule = self._push_validation(policy_controller(self.model)), self.ppo["push_validation"]
        row, text = {"steps": step}, []
        for name, rates in (("policy", recovered), ("holding_still", self.holding_still)):
            for d, direction in enumerate(rule["directions"]):
                row |= {f"{name}/{direction}_{f:g}N": float(rates[i, d])
                        for i, f in enumerate(rule["forces"])}
                text.append(f"{name} {direction} " + "/".join(f"{r:.0%}" for r in rates[:, d]))
        if rule["forces"]:
            self.push_log.write(row)
            print(f"{step:>10,} steps  {'/'.join(f'{f:g}' for f in rule['forces'])} N pushes, no noise: "
                  + ", ".join(text), flush=True)
        if self.curriculum["levels"]:
            self._judge_level(step)

        self._judge_progress(step, summary["survival"], float(recovered.mean()) if recovered.size else 0.0)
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
