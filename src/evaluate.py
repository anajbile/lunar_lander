"""
Evaluation script for the SAR Drone DQN agent.

Evaluates a trained model on the held-out set of 20 survivor target positions
(generated with a fixed seed, never seen during training). Computes success
rate, crash rate, mean reward, and mean episode length, plus v2 diagnostics:
  - Per-episode CSV (one row per eval episode)
  - Trajectory CSVs for one successful and one failed episode
  - Median episode length and fraction of episodes hitting the timeout

The 'fraction hitting timeout' metric directly measures the hovering pathology
from v1: if the agent is farming shaping reward near the survivor instead of
committing to a landing, the episode truncates at the base env's 1000-step
cap. A low timeout fraction means the agent is deciding (land or crash).

Usage:
    python -m src.evaluate --model results/v2/models/treatment_seed0/dqn_sar_final \\
        --experiment_name treatment --results_root results/v2
"""

import argparse
import csv
import glob
import json
import os

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN

from src.survivor_wrapper import SurvivorRescueWrapper
from src.utils import load_config, generate_eval_targets


def _make_eval_env(config, render_mode=None, proximity_bonus_scale=None):
    """Build an identically configured eval wrapper (keeps shaping_scale in sync).

    proximity_bonus_scale overrides the config value when provided. Pass 0
    when evaluating baseline models so eval rewards match what those models
    were trained against (baseline never saw the proximity bonus).
    """
    base_env = gym.make("LunarLander-v3", render_mode=render_mode)
    pbs = (config["proximity_bonus_scale"] if proximity_bonus_scale is None
           else proximity_bonus_scale)
    return SurvivorRescueWrapper(
        base_env,
        target_x_range=tuple(config["target_x_range"]),
        distance_coeff=config["distance_coeff"],
        speed_coeff=config["speed_coeff"],
        angle_coeff=config["angle_coeff"],
        leg_coeff=config["leg_coeff"],
        main_engine_cost=config["main_engine_cost"],
        side_engine_cost=config["side_engine_cost"],
        crash_penalty=config["crash_penalty"],
        landing_bonus=config["landing_bonus"],
        shaping_scale=config["shaping_scale"],
        time_penalty=config["time_penalty"],
        proximity_bonus_scale=pbs,
        proximity_bonus_radius=config["proximity_bonus_radius"],
    )


def evaluate_model(model_path, config, record_gif=False, gif_path=None,
                   experiment_name="treatment", results_root="results",
                   proximity_bonus_scale=None):
    """Evaluate a trained DQN model on the held-out target set.

    Runs 5 episodes per target x 20 targets = 100 episodes with a
    deterministic policy (no epsilon-greedy exploration). This tests
    the learned Q-function's greedy policy: a* = argmax_a Q(s, a, w)
    (Lecture 5: at test time, we exploit the learned value function).

    Writes:
      {results_root}/eval/{experiment_name}_{seed_str}_metrics.json
      {results_root}/eval_per_position_{experiment_name}_{seed_str}.csv
      {results_root}/trajectories/{experiment_name}_{seed_str}_success.csv
      {results_root}/trajectories/{experiment_name}_{seed_str}_fail.csv
    """
    model = DQN.load(model_path)

    targets = generate_eval_targets(
        seed=config["eval_seed"],
        n_targets=config["n_eval_targets"],
        x_range=tuple(config["target_x_range"]),
    )

    n_episodes_per_target = config["episodes_per_target"]
    threshold_primary = config["success_threshold_primary"]
    threshold_strict = config["success_threshold_strict"]
    threshold_ultra = config.get("success_threshold_ultra", 0.05)

    all_rewards = []
    all_lengths = []
    all_success_primary = []
    all_success_strict = []
    all_success_ultra = []
    all_crashes = []
    all_truncated = []
    all_landing_distances = []  # only populated for landing episodes (no crash, no truncation)
    per_episode_rows = []
    per_target_results = []

    first_success_trajectory = None
    first_fail_trajectory = None

    for t_idx, (tx, ty) in enumerate(targets):
        target_rewards = []
        target_success_primary = []
        target_success_strict = []
        target_success_ultra = []
        target_crashes = []
        target_lengths = []
        target_landing_distances = []

        for ep in range(n_episodes_per_target):
            env = _make_eval_env(config, proximity_bonus_scale=proximity_bonus_scale)
            obs, _ = env.reset(seed=t_idx * 100 + ep, target_pos=(tx, ty))

            trajectory = []
            total_reward = 0.0
            steps = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                # Snapshot state BEFORE step for the trajectory row
                lander_x = float(obs[0])
                lander_y = float(obs[1])
                vx = float(obs[2])
                vy = float(obs[3])
                angle = float(obs[4])
                dist_to_target = float(np.sqrt((lander_x - tx) ** 2 + (lander_y - ty) ** 2))

                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                steps += 1

                trajectory.append({
                    "t": steps,
                    "lander_x": lander_x,
                    "lander_y": lander_y,
                    "vx": vx,
                    "vy": vy,
                    "angle": angle,
                    "distance_to_target": dist_to_target,
                    "action": int(action),
                    "reward": float(reward),
                    "shaping_reward_component": float(info["shaping_scaled"]),
                })

            # Determine success
            crashed = env._is_crashed()
            final_x = float(obs[0])
            left_leg = float(obs[6])
            right_leg = float(obs[7])
            dist_to_target_final = abs(final_x - tx)

            is_landing = (
                terminated and not crashed
                and left_leg == 1.0 and right_leg == 1.0
            )
            success_primary = is_landing and dist_to_target_final < threshold_primary
            success_strict  = is_landing and dist_to_target_final < threshold_strict
            success_ultra   = is_landing and dist_to_target_final < threshold_ultra
            # Use full Euclidean distance (not just |dx|) for the landing
            # precision metric, since y is ~0 at touchdown but not exactly 0.
            landing_distance_full = float(np.sqrt(
                (final_x - tx) ** 2 + (float(obs[1]) - ty) ** 2
            )) if is_landing else None

            # Capture first success trajectory and first fail trajectory
            if success_primary and first_success_trajectory is None:
                first_success_trajectory = {
                    "target_x": tx, "target_y": ty,
                    "reward": total_reward, "length": steps,
                    "trajectory": trajectory,
                }
            if (not success_primary) and first_fail_trajectory is None:
                first_fail_trajectory = {
                    "target_x": tx, "target_y": ty,
                    "reward": total_reward, "length": steps,
                    "crashed": crashed, "truncated": truncated,
                    "trajectory": trajectory,
                }

            target_rewards.append(total_reward)
            target_success_primary.append(success_primary)
            target_success_strict.append(success_strict)
            target_success_ultra.append(success_ultra)
            target_crashes.append(crashed)
            target_lengths.append(steps)
            if landing_distance_full is not None:
                target_landing_distances.append(landing_distance_full)

            per_episode_rows.append({
                "target_x": tx,
                "target_y": ty,
                "episode_idx": ep,
                "reward": total_reward,
                "success_primary": int(success_primary),
                "success_strict": int(success_strict),
                "success_ultra": int(success_ultra),
                "crashed": int(crashed),
                "episode_length": steps,
                "truncated": int(truncated),
                "final_lander_x": final_x,
                "final_dist_to_target": dist_to_target_final,
                "is_landing": int(is_landing),
                "landing_distance_full": (landing_distance_full if landing_distance_full is not None else ""),
            })
            env.close()

        per_target_results.append({
            "target_x": tx,
            "target_y": ty,
            "dist_from_origin": abs(tx),
            "mean_reward": float(np.mean(target_rewards)),
            "success_rate_primary": float(np.mean(target_success_primary)),
            "success_rate_strict": float(np.mean(target_success_strict)),
            "success_rate_ultra": float(np.mean(target_success_ultra)),
            "crash_rate": float(np.mean(target_crashes)),
            "mean_length": float(np.mean(target_lengths)),
            "mean_landing_distance": (float(np.mean(target_landing_distances))
                                      if target_landing_distances else None),
            "n_landings": len(target_landing_distances),
        })

        all_rewards.extend(target_rewards)
        all_lengths.extend(target_lengths)
        all_success_primary.extend(target_success_primary)
        all_success_strict.extend(target_success_strict)
        all_success_ultra.extend(target_success_ultra)
        all_crashes.extend(target_crashes)
        all_landing_distances.extend(target_landing_distances)
        # Rebuild truncated list by reading back the last n rows
        all_truncated.extend([r["truncated"] == 1 for r in per_episode_rows[-n_episodes_per_target:]])

    metrics = {
        "model_path": model_path,
        "experiment_name": experiment_name,
        "n_targets": len(targets),
        "episodes_per_target": n_episodes_per_target,
        "total_episodes": len(all_rewards),
        "mean_reward": float(np.mean(all_rewards)),
        "std_reward": float(np.std(all_rewards)),
        "success_rate_primary": float(np.mean(all_success_primary)),
        "success_rate_strict": float(np.mean(all_success_strict)),
        "success_rate_ultra": float(np.mean(all_success_ultra)),
        "crash_rate": float(np.mean(all_crashes)),
        "mean_episode_length": float(np.mean(all_lengths)),
        "median_episode_length": float(np.median(all_lengths)),
        "frac_episodes_hitting_timeout": float(np.mean(all_truncated)),
        "n_landing_episodes": len(all_landing_distances),
        "mean_landing_distance": (float(np.mean(all_landing_distances))
                                   if all_landing_distances else None),
        "median_landing_distance": (float(np.median(all_landing_distances))
                                     if all_landing_distances else None),
        "per_target": per_target_results,
    }

    # ---- Print summary ----
    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS: {model_path}")
    print(f"{'='*60}")
    print(f"  Total episodes:        {metrics['total_episodes']}")
    print(f"  Mean reward:           {metrics['mean_reward']:.1f} +/- {metrics['std_reward']:.1f}")
    print(f"  Success rate (0.2):    {metrics['success_rate_primary']*100:.1f}%")
    print(f"  Success rate (0.1):    {metrics['success_rate_strict']*100:.1f}%")
    print(f"  Success rate (0.05):   {metrics['success_rate_ultra']*100:.1f}%")
    print(f"  Crash rate:            {metrics['crash_rate']*100:.1f}%")
    print(f"  Mean episode length:   {metrics['mean_episode_length']:.0f}")
    print(f"  Median episode length: {metrics['median_episode_length']:.0f}")
    print(f"  Frac hitting timeout:  {metrics['frac_episodes_hitting_timeout']*100:.1f}%")
    print(f"  Landing episodes:      {metrics['n_landing_episodes']}")
    if metrics["mean_landing_distance"] is not None:
        print(f"  Mean landing dist:     {metrics['mean_landing_distance']:.4f}")
        print(f"  Median landing dist:   {metrics['median_landing_distance']:.4f}")

    # ---- Save metrics JSON ----
    seed_str = os.path.basename(os.path.dirname(model_path))
    os.makedirs(f"{results_root}/eval", exist_ok=True)
    metrics_path = f"{results_root}/eval/{experiment_name}_{seed_str}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics JSON:   {metrics_path}")

    # ---- Save per-episode CSV (diagnostic (a)) ----
    os.makedirs(results_root, exist_ok=True)
    per_pos_path = f"{results_root}/eval_per_position_{experiment_name}_{seed_str}.csv"
    with open(per_pos_path, "w", newline="") as f:
        fieldnames = ["target_x", "target_y", "episode_idx", "reward",
                      "success_primary", "success_strict", "success_ultra",
                      "crashed", "episode_length", "truncated",
                      "final_lander_x", "final_dist_to_target",
                      "is_landing", "landing_distance_full"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_episode_rows:
            writer.writerow(row)
    print(f"  Per-episode CSV: {per_pos_path}")

    # ---- Save trajectory CSVs (diagnostic (b)) ----
    traj_dir = f"{results_root}/trajectories"
    os.makedirs(traj_dir, exist_ok=True)

    def _write_trajectory(path, record):
        if record is None:
            print(f"  (no trajectory captured for {path})")
            return
        with open(path, "w", newline="") as f:
            fieldnames = ["t", "lander_x", "lander_y", "vx", "vy", "angle",
                          "distance_to_target", "action", "reward",
                          "shaping_reward_component"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in record["trajectory"]:
                writer.writerow(r)

    success_path = f"{traj_dir}/{experiment_name}_{seed_str}_success.csv"
    fail_path = f"{traj_dir}/{experiment_name}_{seed_str}_fail.csv"
    _write_trajectory(success_path, first_success_trajectory)
    _write_trajectory(fail_path, first_fail_trajectory)
    print(f"  Trajectories:   {success_path}")
    print(f"                  {fail_path}")

    if record_gif:
        _record_gif(model, targets[0], config, gif_path, experiment_name, results_root)

    return metrics


def _record_gif(model, target, config, gif_path=None, experiment_name="treatment",
                results_root="results"):
    """Record a GIF of one episode on a held-out target."""
    import imageio

    tx, ty = target
    env = _make_eval_env(config, render_mode="rgb_array")
    obs, _ = env.reset(seed=999, target_pos=(tx, ty))
    frames = [env.render()]

    terminated = False
    truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        frames.append(env.render())

    if gif_path is None:
        os.makedirs(f"{results_root}/gifs", exist_ok=True)
        gif_path = f"{results_root}/gifs/{experiment_name}_landing.gif"

    imageio.mimsave(gif_path, frames, fps=30, loop=0)
    print(f"  GIF saved: {gif_path} ({len(frames)} frames)")
    env.close()


def build_summary(results_root="results", output_path=None):
    """Aggregate all metrics JSON files in {results_root}/eval/ into a summary.md table.

    Columns: condition, seed, mean_reward, success@0.2, success@0.1, crash_rate,
    mean_ep_length, median_ep_length, frac_episodes_hitting_timeout.

    This is the key v2 comparison table — in particular, frac_episodes_hitting_timeout
    directly measures whether the hovering pathology is fixed.
    """
    metrics_files = sorted(glob.glob(f"{results_root}/eval/*_metrics.json"))
    if not metrics_files:
        print(f"No metrics files found in {results_root}/eval/")
        return

    rows = []
    for path in metrics_files:
        with open(path) as f:
            m = json.load(f)
        # Parse condition and seed from the filename or model_path
        # filename example: treatment_treatment_seed0_metrics.json
        # model_path example: results/v2/models/treatment_seed0/dqn_sar_final
        model_path = m.get("model_path", "")
        seed_dir = os.path.basename(os.path.dirname(model_path))  # e.g. treatment_seed0
        # seed_dir is "<condition>_seed<N>"
        if "_seed" in seed_dir:
            condition, seed_part = seed_dir.rsplit("_seed", 1)
            seed = int(seed_part)
        else:
            condition = m.get("experiment_name", "?")
            seed = -1

        rows.append({
            "condition": condition,
            "seed": seed,
            "mean_reward": m["mean_reward"],
            "success_02": m["success_rate_primary"] * 100,
            "success_01": m["success_rate_strict"] * 100,
            "success_005": m.get("success_rate_ultra", float("nan")) * 100,
            "crash_rate": m["crash_rate"] * 100,
            "mean_ep_length": m["mean_episode_length"],
            "median_ep_length": m["median_episode_length"],
            "frac_timeout": m.get("frac_episodes_hitting_timeout", float("nan")) * 100,
            "n_landings": m.get("n_landing_episodes", float("nan")),
            "mean_landing_dist": (m.get("mean_landing_distance")
                                  if m.get("mean_landing_distance") is not None
                                  else float("nan")),
        })

    rows.sort(key=lambda r: (r["condition"], r["seed"]))

    # Build markdown table
    header = ("| condition | seed | mean_reward | success@0.2 | success@0.1 | "
              "success@0.05 | crash_rate | mean_ep_length | median_ep_length | "
              "frac_timeout | n_landings | mean_landing_dist |")
    sep = ("|-----------|------|-------------|-------------|-------------|"
           "--------------|------------|----------------|------------------|"
           "--------------|------------|-------------------|")
    lines = [header, sep]
    for r in rows:
        mld = (f"{r['mean_landing_dist']:.4f}"
               if not (isinstance(r['mean_landing_dist'], float) and np.isnan(r['mean_landing_dist']))
               else "n/a")
        lines.append(
            f"| {r['condition']} | {r['seed']} | {r['mean_reward']:.2f} | "
            f"{r['success_02']:.1f}% | {r['success_01']:.1f}% | "
            f"{r['success_005']:.1f}% | {r['crash_rate']:.1f}% | "
            f"{r['mean_ep_length']:.1f} | {r['median_ep_length']:.1f} | "
            f"{r['frac_timeout']:.1f}% | {int(r['n_landings'])} | {mld} |"
        )

    # Also compute per-condition aggregates
    by_cond = {}
    for r in rows:
        by_cond.setdefault(r["condition"], []).append(r)

    lines.append("")
    lines.append("## Per-condition means (across seeds)")
    lines.append("")
    lines.append("| condition | n_seeds | mean_reward | success@0.2 | success@0.1 | "
                 "success@0.05 | crash_rate | mean_ep_length | median_ep_length | "
                 "frac_timeout | mean_landing_dist |")
    lines.append("|-----------|---------|-------------|-------------|-------------|"
                 "--------------|------------|----------------|------------------|"
                 "--------------|-------------------|")
    for cond, cond_rows in sorted(by_cond.items()):
        n = len(cond_rows)
        mr = np.mean([r["mean_reward"] for r in cond_rows])
        s02 = np.mean([r["success_02"] for r in cond_rows])
        s01 = np.mean([r["success_01"] for r in cond_rows])
        s005 = np.mean([r["success_005"] for r in cond_rows])
        cr = np.mean([r["crash_rate"] for r in cond_rows])
        me = np.mean([r["mean_ep_length"] for r in cond_rows])
        med = np.mean([r["median_ep_length"] for r in cond_rows])
        ft = np.mean([r["frac_timeout"] for r in cond_rows])
        mlds = [r["mean_landing_dist"] for r in cond_rows
                if not (isinstance(r["mean_landing_dist"], float) and np.isnan(r["mean_landing_dist"]))]
        mld_str = f"{np.mean(mlds):.4f}" if mlds else "n/a"
        lines.append(
            f"| {cond} | {n} | {mr:.2f} | {s02:.1f}% | {s01:.1f}% | "
            f"{s005:.1f}% | {cr:.1f}% | {me:.1f} | {med:.1f} | {ft:.1f}% | "
            f"{mld_str} |"
        )

    body = "# Evaluation Summary\n\n" + "\n".join(lines) + "\n"
    if output_path is None:
        output_path = f"{results_root}/summary.md"
    with open(output_path, "w") as f:
        f.write(body)

    print("\n" + body)
    print(f"Summary written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate DQN SAR Drone agent")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to saved model")
    parser.add_argument("--config", type=str, default="configs/dqn_config.yaml")
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--gif_path", type=str, default=None)
    parser.add_argument("--experiment_name", type=str, default="treatment")
    parser.add_argument("--results_root", type=str, default="results",
                        help="Root directory for output (e.g. results/v2)")
    parser.add_argument("--summary_only", action="store_true",
                        help="Skip evaluation; just aggregate existing metrics into summary.md")
    parser.add_argument("--proximity_bonus_scale", type=float, default=None,
                        help="Override proximity_bonus_scale at eval time. "
                             "Pass 0 when evaluating baseline models so eval rewards "
                             "match what those models were trained against.")
    args = parser.parse_args()

    if args.summary_only:
        build_summary(results_root=args.results_root)
        return

    if not args.model:
        parser.error("--model is required unless --summary_only is set")

    config = load_config(args.config)
    evaluate_model(
        model_path=args.model,
        config=config,
        record_gif=args.gif,
        gif_path=args.gif_path,
        experiment_name=args.experiment_name,
        results_root=args.results_root,
        proximity_bonus_scale=args.proximity_bonus_scale,
    )


if __name__ == "__main__":
    main()
