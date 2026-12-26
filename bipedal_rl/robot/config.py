"""Load the robot description and derive the values other modules share."""
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "robot.yaml"
SIDES = ("left", "right")


def without_ranges(robot: dict) -> dict:
    """The robot without its joint ranges, the only thing the flexible variant changes
    about its body. Used to tell whether two robots stand and walk alike."""
    joints = {name: {k: v for k, v in j.items() if k != "range"} for name, j in robot["joints"].items()}
    return robot | {"variant": robot["variant"] | {"flexible": False}, "joints": joints}


def load_config(path=DEFAULT_CONFIG, *, hip_roll=None, planar=None, flexible=None) -> dict:
    """Read a robot YAML file, optionally overriding the variant switches."""
    cfg = yaml.safe_load(Path(path).read_text())
    if hip_roll is not None:
        cfg["variant"]["hip_roll"] = hip_roll
    if planar is not None:
        cfg["variant"]["planar"] = planar
    if flexible is not None:
        cfg["variant"]["flexible"] = flexible
    if cfg["variant"]["flexible"]:
        for joint, limits in cfg["flexible"].items():
            cfg["joints"][joint]["range"] = limits
    if cfg["variant"]["planar"] and cfg["variant"]["hip_roll"]:
        raise ValueError("planar mode locks roll, so hip_roll cannot be combined with it")
    return cfg


def leg_joints(cfg) -> list[str]:
    """Actuated joints of one leg, from hip to foot."""
    roll = ["hip_roll"] if cfg["variant"]["hip_roll"] else []
    return roll + ["hip_pitch", "knee", "ankle"]


def joint_names(cfg) -> list[str]:
    """All actuated joints. This order defines the action order."""
    return [f"{side}_{joint}" for side in SIDES for joint in leg_joints(cfg)]
