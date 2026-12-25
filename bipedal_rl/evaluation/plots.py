"""Figures for a training run.

    python -m bipedal_rl.evaluation.plots runs/<name>
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Colour-blind-safe, in fixed order.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def _read(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def _style(ax, title, percent=False):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    if percent:
        ax.set_ylim(-0.02, 1.02)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))


def plot_learning_curves(folder: Path) -> Path:
    progress, evaluation = _read(folder / "progress.csv"), _read(folder / "evaluations.csv")
    config = folder / "config.json"
    warm_start = config.exists() and "init" in json.loads(config.read_text())
    first = "starting policy" if warm_start else "untrained network"
    x, ex = progress["steps"] / 1000, evaluation["steps"] / 1000
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
    for ax, title, key, eval_key in (
            (axes[0, 0], "Reward per episode", "reward", "reward"),
            (axes[0, 1], "Episode length (s)", "episode_seconds", "seconds"),
            (axes[0, 2], "Survival rate", "survival", "survival")):
        _style(ax, title, percent=key == "survival")
        ax.plot(x, progress[key], color=BLUE, linewidth=2, label="training, with exploration noise")
        ax.plot(ex, evaluation[eval_key], color=ORANGE, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", label="evaluation, no noise")
        ax.axhline(evaluation[eval_key][0], color=MUTED, linewidth=1,
                   label=f"{first}, no noise" if ex[0] == 0
                   else f"policy at {ex[0]:.0f}k steps, no noise")
    _style(axes[1, 0], "Exploration noise (action std)")
    axes[1, 0].plot(x, progress["action_std"], color=BLUE, linewidth=2)
    _style(axes[1, 1], "Value network: explained variance")
    axes[1, 1].plot(x, progress["explained_variance"], color=BLUE, linewidth=2)
    axes[1, 1].set_ylim(min(0, np.nanmin(progress["explained_variance"])) - 0.02, 1.02)
    _style(axes[1, 2], "Training speed (steps/s)")
    axes[1, 2].plot(x, progress["steps_per_second"], color=BLUE, linewidth=2)
    axes[1, 2].set_ylim(0, progress["steps_per_second"].max() * 1.15)
    for ax in axes[1]:
        ax.set_xlabel("thousand steps", fontsize=9, color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"Learning curves: {folder.name}", x=0.01, ha="left", fontsize=13, color=INK)
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=9,
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = folder / "learning_curves.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_validation(folder: Path) -> Path | None:
    """Strong pushes recovered without noise, over the course of training."""
    if not (folder / "push_validation.csv").exists():
        return None
    data = _read(folder / "push_validation.csv")
    x = data["steps"] / 1000
    tests = [k.removeprefix("policy/").removesuffix("N").split("_") for k in data
             if k.startswith("policy/")]
    directions, forces = (list(dict.fromkeys(t[i] for t in tests)) for i in (0, 1))
    fig, axes = plt.subplots(len(directions), len(forces), sharex=True, squeeze=False,
                             figsize=(4 * len(forces), 3 * len(directions)))
    for row, direction in zip(axes, directions):
        for ax, force in zip(row, forces):
            _style(ax, f"{direction.capitalize()}, {force} N", percent=True)
            ax.plot(x, data[f"policy/{direction}_{force}N"], color=BLUE, linewidth=2, marker="o",
                    markersize=6, markeredgecolor="white", label="policy, no noise")
            ax.plot(x, data[f"holding_still/{direction}_{force}N"], color=AQUA, linewidth=2,
                    label="holding still")
    for ax in axes[-1]:
        ax.set_xlabel("thousand steps", fontsize=9, color=MUTED)
    fig.suptitle(f"Strong pushes recovered: {folder.name}", x=0.01, ha="left", fontsize=13, color=INK)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False,
               fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = folder / "push_validation.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_walking(folder: Path) -> Path | None:
    """Noise-free walking measurements over the course of training."""
    data = _read(folder / "evaluations.csv")
    if "steps_per_10s" not in data:
        return None
    x = data["steps"] / 1000
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for ax, title, key, target in (
            (axes[0, 0], "Forward speed (m/s)", "walk_speed", data["command"][0]),
            (axes[0, 1], "Forward steps per 10 s", "steps_per_10s", None),
            (axes[1, 0], "Steps that alternate feet", "alternation", None),
            (axes[1, 1], "Survival rate", "survival", None)):
        _style(ax, title, percent=key in ("alternation", "survival"))
        ax.plot(x, data[key], color=BLUE, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white")
        if target is not None:
            ax.axhline(target, color=MUTED, linewidth=1)
            ax.annotate("commanded", (x[0], target), xytext=(0, 4), textcoords="offset points",
                        fontsize=9, color=MUTED)
            ax.margins(y=0.15)
    for ax in axes[1]:
        ax.set_xlabel("thousand steps", fontsize=9, color=MUTED)
    fig.suptitle(f"Walking without noise: {folder.name}", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    path = folder / "walking.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_push_recovery(folder: Path, forces, by_force: dict, directions, by_direction: dict) -> Path:
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6), width_ratios=(1, 1.5))
    _style(left, "Pushes recovered, by strength (all directions)", percent=True)
    _style(right, "Pushes recovered, by direction (all strengths)", percent=True)
    for i, (name, color) in enumerate(zip(by_force, (BLUE, ORANGE, AQUA))):
        left.plot(forces, by_force[name], color=color, linewidth=2, marker="o", markersize=7,
                  markeredgecolor="white", label=name)
        right.bar(np.arange(len(directions)) + (i - 1) * 0.26, by_direction[name], width=0.23,
                  color=color)
    left.set_xlabel("push force (N), for 0.1 s", fontsize=9, color=MUTED)
    right.set_xticks(range(len(directions)), [d.replace("-", "-\n") for d in directions])
    fig.suptitle(f"Push recovery: {folder.name}", x=0.01, ha="left", fontsize=13, color=INK)
    fig.legend(loc="upper right", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    path = folder / "push_recovery.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    print("saved", plot_learning_curves(run), plot_validation(run), plot_walking(run))
