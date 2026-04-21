"""
Baseline training script for the SAR Drone experiment.

Trains a DQN agent with IDENTICAL hyperparameters and observation space as
the treatment, but with the reward shaping distance term referencing the
ORIGIN (0, 0) instead of the survivor's position.

This isolates exactly one experimental variable: the reward shaping target.
The baseline agent CAN see the survivor position (dims 8-9 are still in the
observation), but receives no reward signal toward it. We expect this agent
to always land at (0, 0) regardless of survivor position.

Expected result (from approved plan):
  - Baseline success rate degrades as target distance from origin increases.
  - Treatment agent lands near the survivor consistently.

Usage:
    python -m src.baseline_train --seed 0 --device cpu
"""

import math
import gymnasium as gym
import numpy as np

from src.survivor_wrapper import SurvivorRescueWrapper
from src.train import train
from src.utils import load_config


class BaselineWrapper(SurvivorRescueWrapper):
    """Baseline variant: shaping distance targets the ORIGIN, not the survivor.

    Inherits the full SurvivorRescueWrapper reward machinery (v3: shaping_scale,
    time_penalty, base-env terminal pass-through, potential-to-zero on terminal)
    and overrides ONLY the shaping potential. The distance term references
    (0, 0) instead of (target_x, target_y); velocity / angle / leg-contact
    components are unchanged.

    The survivor offset is still visible in observation dims 8-9 — the baseline
    CAN see the survivor, it just receives no reward gradient toward it. This
    is the experimental control: only the shaping target differs from treatment.
    """

    def _phi(self, x, y, vx, vy, angle, left_leg, right_leg):
        """Shaping potential targeting the ORIGIN instead of the survivor."""
        return (
            self.distance_coeff * math.sqrt(x * x + y * y)
            + self.speed_coeff * math.sqrt(vx * vx + vy * vy)
            + self.angle_coeff * abs(angle)
            + self.leg_coeff * left_leg
            + self.leg_coeff * right_leg
        )


def make_baseline_env(config):
    """Create the baseline-wrapped LunarLander-v3 environment."""
    base_env = gym.make("LunarLander-v3")
    env = BaselineWrapper(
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
        # v4: proximity bonus is treatment-only. Baseline gets 0 to keep the
        # only differences (shaping target, proximity bonus) part of the same
        # "engineer reward for the variable target" intervention.
        proximity_bonus_scale=0.0,
        proximity_bonus_radius=config["proximity_bonus_radius"],
    )
    return env


def main():
    import argparse
    from src.utils import set_seed, select_device, get_log_dir, get_model_dir
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import CheckpointCallback
    import time
    import os

    parser = argparse.ArgumentParser(description="Train BASELINE DQN on LunarLander-v3")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps", "auto"])
    parser.add_argument("--total_timesteps", type=int, default=None)
    parser.add_argument("--config", type=str, default="configs/dqn_config.yaml")
    parser.add_argument("--results_root", type=str, default="results",
                        help="Root directory for logs/models output (e.g. results/v2)")
    args = parser.parse_args()

    config = load_config(args.config)
    timesteps = args.total_timesteps or config["total_timesteps"]
    experiment_name = "baseline"

    set_seed(args.seed)
    device = select_device(args.device)

    log_dir = get_log_dir(base_dir=f"{args.results_root}/logs",
                          experiment_name=experiment_name, seed=args.seed)
    model_path = get_model_dir(base_dir=f"{args.results_root}/models",
                               experiment_name=experiment_name, seed=args.seed)

    env = make_baseline_env(config)

    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=config["learning_rate"],
        buffer_size=config["buffer_size"],
        learning_starts=config["learning_starts"],
        batch_size=config["batch_size"],
        gamma=config["gamma"],
        exploration_fraction=config["exploration_fraction"],
        exploration_initial_eps=config["exploration_initial_eps"],
        exploration_final_eps=config["exploration_final_eps"],
        target_update_interval=config["target_update_interval"],
        train_freq=config["train_freq"],
        gradient_steps=config["gradient_steps"],
        policy_kwargs=dict(net_arch=config["net_arch"]),
        tensorboard_log=log_dir,
        seed=args.seed,
        device=device,
        verbose=1,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=model_path,
        name_prefix="dqn_baseline",
    )

    print(f"Training BASELINE DQN | seed={args.seed} | device={device} | timesteps={timesteps}")
    print(f"  Logs:   {log_dir}")
    print(f"  Models: {model_path}")

    start = time.time()
    model.learn(
        total_timesteps=timesteps,
        callback=checkpoint_callback,
        log_interval=10,
        tb_log_name="DQN",
    )
    elapsed = time.time() - start

    final_path = os.path.join(model_path, "dqn_baseline_final")
    model.save(final_path)
    print(f"Baseline training complete. Wall-clock: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"Final model saved: {final_path}")
    env.close()


if __name__ == "__main__":
    main()
