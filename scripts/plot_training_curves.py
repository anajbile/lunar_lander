"""
Generate training curve plots from TensorBoard logs.

Produces two plots:
1. Mean episode reward vs. timestep (treatment vs. baseline, mean +/- std across 3 seeds)
2. Mean episode length vs. timestep

Reads SB3's TensorBoard event files and interpolates onto a common timestep
grid so that seeds with slightly different logging points can be averaged.
"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:
    raise ImportError("tensorboard is required: pip install tensorboard")


def load_scalar(log_dir, tag):
    """Load a scalar time series from a TensorBoard event file.

    Args:
        log_dir: Path to the directory containing the events file.
        tag: Scalar tag name (e.g., 'rollout/ep_rew_mean').

    Returns:
        steps: numpy array of timesteps.
        values: numpy array of scalar values.
    """
    ea = EventAccumulator(log_dir)
    ea.Reload()
    if tag not in ea.Tags().get("scalars", []):
        available = ea.Tags().get("scalars", [])
        raise ValueError(f"Tag '{tag}' not found. Available: {available}")
    events = ea.Scalars(tag)
    steps = np.array([e.step for e in events])
    values = np.array([e.value for e in events])
    return steps, values


def interpolate_to_grid(steps, values, grid):
    """Interpolate a time series onto a common grid for cross-seed averaging."""
    return np.interp(grid, steps, values)


def load_experiment(base_dir, experiment_name, seeds, tag):
    """Load and align a scalar across multiple seeds.

    Returns:
        grid: Common timestep grid.
        mean: Mean values across seeds.
        std: Std values across seeds.
    """
    all_steps = []
    all_values = []

    for seed in seeds:
        log_dir = os.path.join(base_dir, f"{experiment_name}_seed{seed}")
        # Find the event file (may be in a subdirectory like DQN_1/)
        event_dirs = glob.glob(os.path.join(log_dir, "**", "events.out.tfevents.*"), recursive=True)
        if not event_dirs:
            raise FileNotFoundError(f"No event files found in {log_dir}")
        event_dir = os.path.dirname(event_dirs[0])
        steps, values = load_scalar(event_dir, tag)
        all_steps.append(steps)
        all_values.append(values)

    # Create common grid from 0 to the minimum max step across seeds
    max_step = min(s[-1] for s in all_steps)
    grid = np.linspace(0, max_step, 500)

    interpolated = np.array([interpolate_to_grid(s, v, grid) for s, v in zip(all_steps, all_values)])
    mean = np.mean(interpolated, axis=0)
    std = np.std(interpolated, axis=0)

    return grid, mean, std


def main():
    base_dir = "results/logs"
    seeds = [0, 1, 2]
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    # --- Plot 1: Reward curves ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Reward
    ax = axes[0]
    for experiment, color, label in [
        ("treatment", "#2196F3", "Treatment (survivor-targeted)"),
        ("baseline", "#FF5722", "Baseline (origin-targeted)"),
    ]:
        grid, mean, std = load_experiment(base_dir, experiment, seeds, "rollout/ep_rew_mean")
        ax.plot(grid, mean, color=color, label=label, linewidth=1.5)
        ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.2)

    ax.set_xlabel("Timesteps", fontsize=12)
    ax.set_ylabel("Mean Episode Reward", fontsize=12)
    ax.set_title("Training Reward Curves", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    # Episode length
    ax = axes[1]
    for experiment, color, label in [
        ("treatment", "#2196F3", "Treatment (survivor-targeted)"),
        ("baseline", "#FF5722", "Baseline (origin-targeted)"),
    ]:
        grid, mean, std = load_experiment(base_dir, experiment, seeds, "rollout/ep_len_mean")
        ax.plot(grid, mean, color=color, label=label, linewidth=1.5)
        ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.2)

    ax.set_xlabel("Timesteps", fontsize=12)
    ax.set_ylabel("Mean Episode Length", fontsize=12)
    ax.set_title("Episode Length Curves", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    reward_path = os.path.join(output_dir, "training_curves.png")
    fig.savefig(reward_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {reward_path}")
    plt.close()

    # --- Plot 2: Per-target success comparison (from eval JSON) ---
    import json

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Load all eval results
    treatment_targets = defaultdict(list)
    baseline_targets = defaultdict(list)

    for seed in seeds:
        # Treatment
        treatment_files = glob.glob(f"results/eval/treatment_*seed{seed}*metrics.json")
        for f in treatment_files:
            with open(f) as fh:
                data = json.load(fh)
            for t in data["per_target"]:
                treatment_targets[round(t["target_x"], 3)].append(t["success_rate_primary"])

        # Baseline
        baseline_files = glob.glob(f"results/eval/baseline_*seed{seed}*metrics.json")
        for f in baseline_files:
            with open(f) as fh:
                data = json.load(fh)
            for t in data["per_target"]:
                baseline_targets[round(t["target_x"], 3)].append(t["success_rate_primary"])

    # Bar chart: overall success rate
    ax = axes[0]
    treatment_all = [v for vals in treatment_targets.values() for v in vals]
    baseline_all = [v for vals in baseline_targets.values() for v in vals]

    bars = ax.bar(
        [0, 1],
        [np.mean(treatment_all) * 100, np.mean(baseline_all) * 100],
        yerr=[np.std(treatment_all) * 100 / np.sqrt(len(treatment_all)),
              np.std(baseline_all) * 100 / np.sqrt(len(baseline_all))],
        color=["#2196F3", "#FF5722"],
        capsize=5,
        width=0.5,
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Treatment", "Baseline"], fontsize=12)
    ax.set_ylabel("Success Rate (%)", fontsize=12)
    ax.set_title("Success Rate (0.2 threshold)", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, [np.mean(treatment_all) * 100, np.mean(baseline_all) * 100]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")

    # Scatter: per-target success vs distance from origin
    ax = axes[1]
    for targets, color, label, marker in [
        (treatment_targets, "#2196F3", "Treatment", "o"),
        (baseline_targets, "#FF5722", "Baseline", "s"),
    ]:
        xs = []
        ys = []
        for tx, rates in sorted(targets.items()):
            xs.append(abs(tx))
            ys.append(np.mean(rates) * 100)
        ax.scatter(xs, ys, color=color, label=label, marker=marker, s=50, alpha=0.7)

        # Trend line
        if len(xs) > 1:
            z = np.polyfit(xs, ys, 1)
            p = np.poly1d(z)
            x_line = np.linspace(min(xs), max(xs), 100)
            ax.plot(x_line, p(x_line), color=color, linestyle="--", alpha=0.5)

    ax.set_xlabel("Target Distance from Origin", fontsize=12)
    ax.set_ylabel("Success Rate (%)", fontsize=12)
    ax.set_title("Success vs. Target Distance", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    comparison_path = os.path.join(output_dir, "comparison_plots.png")
    fig.savefig(comparison_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {comparison_path}")
    plt.close()


if __name__ == "__main__":
    main()
