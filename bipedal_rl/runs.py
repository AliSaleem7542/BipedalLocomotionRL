"""Run folders: everything needed to reproduce, resume or evaluate a training run.

runs/<name>/
    config.json         stage, environment, robot and PPO settings, seed, versions
    robot.xml           the exact MuJoCo model
    checkpoints/        step_<n>.zip (step 0 is the untrained network), best.zip
    progress.csv        one row per PPO update
    evaluations.csv     periodic evaluations without exploration noise
    sessions.csv        time, speed and peak memory of each training session
    tensorboard/
"""
import hashlib
import json
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import yaml
from stable_baselines3 import PPO

from .envs import BipedEnv
from .envs.config import CONFIG_DIR, load_stage, merge
from .robot import load_config
from .robot.build_model import build_xml

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"


def _git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip()


def create_run(folder: Path, stage: str, ppo: dict, seed: int, *, hip_roll=None, planar=None,
               flexible=None) -> dict:
    """Make the folder and write its configuration. Never overwrites a run."""
    robot = load_config(hip_roll=hip_roll, planar=planar, flexible=flexible)
    config = {
        "stage": stage, "seed": seed, "env": load_stage(stage), "robot": robot, "ppo": ppo,
        "git_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain")),
        "versions": {"python": platform.python_version()} | {
            p: version(p) for p in ("mujoco", "gymnasium", "stable-baselines3", "torch", "numpy")},
    }
    (folder / "checkpoints").mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    (folder / "robot.xml").write_text(build_xml(robot))
    return config


def load_run(folder: Path) -> dict:
    """The saved configuration. Settings added to the project since then get their
    defaults, which leave older runs unchanged."""
    config = json.loads((folder / "config.json").read_text())
    for key, file in (("env", "env.yaml"), ("ppo", "ppo.yaml"), ("robot", "robot.yaml")):
        config[key] = merge(yaml.safe_load((CONFIG_DIR / file).read_text()), config[key])
    return config


def make_env(config: dict, stage: str | None = None) -> BipedEnv:
    """The run's own environment, or its robot in a different stage."""
    settings = config["env"]
    if stage:   # keep the inputs the run's policy was built for
        settings = merge(load_stage(stage), {"observation": settings["observation"]})
    return BipedEnv(config=settings,
                    robot_config=config["robot"])


def checkpoints(folder: Path) -> list[Path]:
    """Numbered checkpoints, oldest first."""
    return sorted((folder / "checkpoints").glob("step_*.zip"))


def checkpoint_step(path: Path) -> int:
    return int(path.stem.removeprefix("step_"))


def find_checkpoint(folder: Path, which: str = "latest") -> Path:
    """`which` is latest, best, untrained or a step number."""
    if which == "latest":
        path = checkpoints(folder)[-1]
    elif which == "best":
        path = folder / "checkpoints" / "best.zip"
    else:
        path = checkpoint_path(folder, 0 if which == "untrained" else int(which))
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def checkpoint_path(folder: Path, step: int) -> Path:
    return folder / "checkpoints" / f"step_{step:09d}.zip"


def save_model(model: PPO, path: Path):
    """Write to a temporary file first, so an interruption cannot corrupt `path`."""
    temporary = path.with_name(f"tmp_{path.name}")
    model.save(temporary)
    os.replace(temporary, path)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
