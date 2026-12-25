"""Load environment settings: configs/env.yaml overridden by one stage file."""
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def merge(base: dict, override: dict) -> dict:
    """Recursive merge. Unknown keys are errors, so typos cannot pass silently."""
    result = dict(base)
    for key, value in override.items():
        if key not in base:
            raise KeyError(f"unknown setting: {key!r}")
        result[key] = merge(base[key], value) if isinstance(base[key], dict) else value
    return result


def stage_names() -> list[str]:
    return sorted(p.stem for p in (CONFIG_DIR / "stages").glob("*.yaml"))


def load_stage(stage: str) -> dict:
    path = CONFIG_DIR / "stages" / f"{stage}.yaml"
    if not path.exists():
        raise ValueError(f"unknown stage {stage!r}; available: {', '.join(stage_names())}")
    base = yaml.safe_load((CONFIG_DIR / "env.yaml").read_text())
    return merge(base, yaml.safe_load(path.read_text()) or {})
