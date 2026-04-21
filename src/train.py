"""
Training script for the SAR Drone DQN agent on LunarLander-v3.

Trains a Deep Q-Network (Lecture 5) using Stable-Baselines3. The agent
learns to land near a randomly placed survivor using the custom
SurvivorRescueWrapper, which provides potential-based reward shaping
(Lecture 5, slide 75) toward the survivor's position.

Key DQN components (all from Lecture 5):
- Experience replay buffer: breaks temporal correlation between consecutive
  transitions, restoring the IID assumption for SGD (slide 79).
- Target network: provides stable TD targets r + gamma * max Q_target(s',a'),
  preventing the instability caused by updating both prediction and target
  with the same weights (slides 66-67).
- Epsilon-greedy exploration: decays from fully random to near-greedy,
  ensuring all state-action pairs have nonzero visit probability early in
  training (Lecture 4: epsilon-soft policies).

Usage:
    python -m src.train --seed 0 --device auto
    python -m src.train --seed 0 --device cpu --total_timesteps 10000  # smoke test
"""

import argparse
import time
import os

import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback

from src.survivor_wrapper import SurvivorRescueWrapper
from src.utils import load_config, set_seed, select_device, get_log_dir, get_model_dir


def make_env(config):
    """Create and wrap the LunarLander-v3 environment.

    Returns a SurvivorRescueWrapper that extends the observation space
    to 10 dims and recomputes rewards using distance to a random survivor
    position instead of the origin.
    """
    base_env = gym.make("LunarLander-v3")
    env = SurvivorRescueWrapper(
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
        proximity_bonus_scale=config["proximity_bonus_scale"],
        proximity_bonus_radius=config["proximity_bonus_radius"],
    )
    return env


def train(seed, device, total_timesteps, config, experiment_name="treatment",
          results_root="results"):
    """Train a DQN agent on the SAR drone task.

    The DQN algorithm (Lecture 5) maintains two networks:
    - Online network: updated every gradient step via SGD on the loss
      L = (r + gamma * max_a' Q_target(s', a') - Q(s, a, w))^2
    - Target network: a frozen copy of the online network, updated every
      target_update_interval steps to provide stable TD targets.

    Args:
        seed: Random seed for reproducibility.
        device: 'cpu', 'mps', or 'auto'.
        total_timesteps: Number of environment steps to train for.
        config: Dict of hyperparameters from dqn_config.yaml.
        experiment_name: Name prefix for logs and model saves.

    Returns:
        model: Trained DQN model.
        elapsed: Wall-clock training time in seconds.
    """
    set_seed(seed)
    device = select_device(device)

    log_dir = get_log_dir(base_dir=f"{results_root}/logs",
                          experiment_name=experiment_name, seed=seed)
    model_path = get_model_dir(base_dir=f"{results_root}/models",
                               experiment_name=experiment_name, seed=seed)

    env = make_env(config)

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
        seed=seed,
        device=device,
        verbose=1,
    )

    # Save checkpoints every 50k steps for recovery and intermediate evaluation.
    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=model_path,
        name_prefix="dqn_sar",
    )

    print(f"Training DQN | seed={seed} | device={device} | timesteps={total_timesteps}")
    print(f"  Logs:   {log_dir}")
    print(f"  Models: {model_path}")

    start = time.time()
    model.learn(
        total_timesteps=total_timesteps,
        callback=checkpoint_callback,
        log_interval=10,
        tb_log_name="DQN",
    )
    elapsed = time.time() - start

    # Save final model
    final_path = os.path.join(model_path, "dqn_sar_final")
    model.save(final_path)
    print(f"Training complete. Wall-clock: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"Final model saved: {final_path}")

    env.close()
    return model, elapsed


def main():
    parser = argparse.ArgumentParser(description="Train DQN on SAR Drone LunarLander-v3")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["cpu", "mps", "auto"],
                        help="Compute device (default: auto)")
    parser.add_argument("--total_timesteps", type=int, default=None,
                        help="Override total timesteps from config")
    parser.add_argument("--config", type=str, default="configs/dqn_config.yaml",
                        help="Path to config file")
    parser.add_argument("--experiment_name", type=str, default="treatment",
                        help="Experiment name for logs/models")
    parser.add_argument("--results_root", type=str, default="results",
                        help="Root directory for logs/models output (e.g. results/v2)")
    args = parser.parse_args()

    config = load_config(args.config)
    timesteps = args.total_timesteps or config["total_timesteps"]

    train(
        seed=args.seed,
        device=args.device,
        total_timesteps=timesteps,
        config=config,
        experiment_name=args.experiment_name,
        results_root=args.results_root,
    )


if __name__ == "__main__":
    main()
