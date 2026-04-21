"""
Record a GIF of a successful episode from the best v2 treatment seed.

Iterates through seeds until it finds an episode that lands within the 0.2
success threshold of the survivor, then saves the recorded frames as a GIF.
"""

import os
import gymnasium as gym
import imageio
import numpy as np
from stable_baselines3 import DQN

from src.survivor_wrapper import SurvivorRescueWrapper
from src.utils import load_config


MODEL_PATH = "results/v2/models/treatment_seed3/dqn_sar_final"
TARGET = (-0.5455, 0.0)
GIF_PATH = "results/v2/gifs/treatment_v2_landing.gif"
SUCCESS_THRESHOLD = 0.2


def main():
    config = load_config("configs/dqn_config.yaml")
    model = DQN.load(MODEL_PATH)

    os.makedirs(os.path.dirname(GIF_PATH), exist_ok=True)

    for trial_seed in range(1000):
        base_env = gym.make("LunarLander-v3", render_mode="rgb_array")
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
        )
        obs, _ = env.reset(seed=trial_seed, target_pos=TARGET)
        frames = [env.render()]
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            frames.append(env.render())

        crashed = env._is_crashed()
        final_x = float(obs[0])
        left_leg = float(obs[6])
        right_leg = float(obs[7])
        success = (
            terminated and not crashed
            and left_leg == 1.0 and right_leg == 1.0
            and abs(final_x - TARGET[0]) < SUCCESS_THRESHOLD
        )
        env.close()

        if success:
            imageio.mimsave(GIF_PATH, frames, fps=30, loop=0)
            print(f"Successful episode found at trial_seed={trial_seed}")
            print(f"  final_x = {final_x:.4f}, target_x = {TARGET[0]:.4f}, "
                  f"|delta| = {abs(final_x - TARGET[0]):.4f}")
            print(f"  episode length = {len(frames)} frames")
            print(f"  saved to {GIF_PATH}")
            return

    print(f"No successful episode found in 1000 trials.")


if __name__ == "__main__":
    main()
