"""Checkpoint 6 plots for v3.

(1) Per-position success scatter: x = target_x, y = success rate, one
    series per condition. Aggregates across all 5 seeds.
(2) Trajectory plot: one successful treatment episode (x vs y over time)
    with the survivor position marked.
"""

import csv
import glob
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


def per_position_plot():
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))

    for condition, color, marker in [("treatment", "#2196F3", "o"),
                                     ("baseline", "#FF5722", "s")]:
        # Aggregate success across all seeds per target
        target_success = defaultdict(list)
        files = sorted(glob.glob(f"results/v3/eval_per_position_{condition}_{condition}_seed*.csv"))
        for path in files:
            with open(path) as f:
                for row in csv.DictReader(f):
                    target_success[round(float(row["target_x"]), 4)].append(
                        int(row["success_primary"]))
        xs = sorted(target_success.keys())
        ys = [100 * np.mean(target_success[x]) for x in xs]
        ax.scatter(xs, ys, color=color, label=f"{condition} (5 seeds, 25 eps each)",
                   marker=marker, s=60, alpha=0.8, edgecolor="black", linewidth=0.5)

        # Linear trend
        if len(xs) > 1:
            z = np.polyfit(xs, ys, 1)
            x_line = np.linspace(min(xs), max(xs), 100)
            ax.plot(x_line, np.poly1d(z)(x_line), color=color, linestyle="--", alpha=0.5)

    ax.axvline(x=0, color="gray", linestyle=":", alpha=0.4, label="origin")
    ax.set_xlabel("Survivor target_x", fontsize=12)
    ax.set_ylabel("Success rate (%)", fontsize=12)
    ax.set_title("v3 success rate per held-out target position",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-5, 105)

    out = "results/v3/per_position_success.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close()


def trajectory_plot():
    """Plot one successful treatment trajectory (lander_x vs lander_y over time).

    Picks the seed-4 success trajectory (best treatment seed).
    """
    path = "results/v3/trajectories/treatment_treatment_seed4_success.csv"
    if not os.path.exists(path):
        print(f"Missing trajectory file: {path}")
        return

    rows = list(csv.DictReader(open(path)))
    if not rows:
        print(f"Empty trajectory file: {path}")
        return

    xs = np.array([float(r["lander_x"]) for r in rows])
    ys = np.array([float(r["lander_y"]) for r in rows])
    dist = np.array([float(r["distance_to_target"]) for r in rows])
    ts = np.array([int(r["t"]) for r in rows])

    # The trajectory CSV doesn't store the survivor position, but we can
    # back it out: survivor_x = lander_x + (distance vector x-component) at
    # any step where the lander is at the same y as the survivor (~y=0).
    # Easier: the per-episode CSV records target_x for the captured episode.
    # We need to find which row of the per-episode CSV this trajectory came
    # from. The trajectory logger captures the FIRST success — match it.
    per_ep_path = "results/v3/eval_per_position_treatment_treatment_seed4.csv"
    target_x = None
    target_y = 0.0
    for row in csv.DictReader(open(per_ep_path)):
        if row["success_primary"] == "1":
            target_x = float(row["target_x"])
            break
    if target_x is None:
        print("Could not determine target_x for the captured success trajectory.")
        target_x = 0.0

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: x-y trajectory in space
    ax = axes[0]
    sc = ax.scatter(xs, ys, c=ts, cmap="viridis", s=10, label="lander path")
    plt.colorbar(sc, ax=ax, label="step")
    ax.scatter([target_x], [target_y], color="red", s=300, marker="*",
               edgecolor="black", linewidth=1.5, label=f"survivor (x={target_x:+.3f})", zorder=5)
    ax.scatter([xs[0]], [ys[0]], color="green", s=120, marker="^",
               edgecolor="black", linewidth=1, label="start", zorder=4)
    ax.scatter([xs[-1]], [ys[-1]], color="blue", s=120, marker="v",
               edgecolor="black", linewidth=1, label="touchdown", zorder=4)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5, label="ground")
    ax.set_xlabel("lander_x", fontsize=12)
    ax.set_ylabel("lander_y", fontsize=12)
    ax.set_title(f"Treatment seed 4 — successful landing (target {target_x:+.3f})",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Right: distance to target over time
    ax = axes[1]
    ax.plot(ts, dist, color="#2196F3", linewidth=1.5)
    ax.axhline(y=0.2, color="green", linestyle="--", alpha=0.7, label="success threshold (0.2)")
    ax.axhline(y=0.1, color="darkgreen", linestyle=":", alpha=0.7, label="strict threshold (0.1)")
    ax.set_xlabel("step", fontsize=12)
    ax.set_ylabel("distance to survivor", fontsize=12)
    ax.set_title("Distance to survivor over time", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    out = "results/v3/trajectory_example.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close()


def main():
    per_position_plot()
    trajectory_plot()


if __name__ == "__main__":
    main()
