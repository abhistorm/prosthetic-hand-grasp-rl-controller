"""Figures rendered from actual experiment data (matplotlib, Agg)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .objects import CATEGORY_NAMES

plt.rcParams.update({"figure.dpi": 130, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.3})


def plot_learning_curve(curves: dict[str, list[dict]], path: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for label, curve in curves.items():
        xs = [c["episode"] for c in curve]
        ys = [100 * c["val_success"] for c in curve]
        ax.plot(xs, ys, marker="o", ms=4, lw=2, label=label)
    ax.set_xlabel("Training episodes")
    ax.set_ylabel("Greedy validation success (%)")
    ax.set_title("Q-learning progress (held-out validation objects)")
    ax.set_ylim(0, 103)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_success_by_category(results: dict[str, dict], path: str) -> None:
    labels = [c.replace("_", "\n") for c in CATEGORY_NAMES]
    x = np.arange(len(CATEGORY_NAMES))
    names = list(results.keys())
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, name in enumerate(names):
        vals = [100 * results[name]["by_category"][c]["success_rate"]
                for c in CATEGORY_NAMES]
        ax.bar(x + (i - (len(names) - 1) / 2) * width, vals, width,
               label=name)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Grasp success (%)")
    ax.set_title("Held-out success by object category (100 objects each)")
    ax.set_ylim(0, 108)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_force_traces(examples: list[dict], path: str) -> None:
    """examples: [{title, trace, safe_limit}] from real RL rollouts."""
    fig, axes = plt.subplots(1, len(examples), figsize=(4.2 * len(examples),
                                                          4.2), sharey=True)
    if len(examples) == 1:
        axes = [axes]
    for ax, ex in zip(axes, examples):
        trace = ex["trace"]
        steps = [t["step"] for t in trace]
        ax.plot(steps, [t["target_force"] for t in trace], "--",
                label="commanded target")
        ax.plot(steps, [t["force"] for t in trace], "-o", ms=4,
                label="actual force")
        ax.plot(steps, [t["required_force"] for t in trace], "-",
                label="required (true, hidden)")
        ax.axhline(ex["safe_limit"], color="red", ls=":",
                   label="crush-safe limit (true)")
        ax.set_title(ex["title"], fontsize=10)
        ax.set_xlabel("Control step")
    axes[0].set_ylabel("Per-finger force (N)")
    axes[0].legend(fontsize=8)
    fig.suptitle("RL force profiles on example grasps")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_slip_crush_tradeoff(sweep: list[dict], rl_result: dict,
                             path: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    forces = [s["force"] for s in sweep]
    ax.plot(forces, [100 * s["success_rate"] for s in sweep], "-o",
            label="fixed-force success")
    ax.plot(forces, [100 * s["crush_rate"] for s in sweep], "-s",
            label="fixed-force crush rate")
    ax.plot(forces, [100 * s["drop_rate"] for s in sweep], "-^",
            label="fixed-force drop rate")
    ax.scatter([], [], marker="*", s=220, color="crimson",
               label="RL controller (adaptive)")
    # RL has no single force; mark its success at its mean peak force.
    ax.scatter([rl_result["mean_peak_force"]],
               [100 * rl_result["success_rate"]], marker="*", s=320,
               color="crimson", zorder=5)
    ax.set_xlabel("Fixed per-finger force (N)  [RL marker at its mean peak]")
    ax.set_ylabel("Rate (%)")
    ax.set_title("Why one force cannot fit all objects: slip vs crush")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
