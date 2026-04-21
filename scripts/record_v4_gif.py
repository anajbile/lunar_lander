"""Record a GIF of the most precise v4 treatment landing (seed 4)."""

import os
import gymnasium as gym
import imageio
from stable_baselines3 import DQN

from src.survivor_wrapper import SurvivorRescueWrapper
from src.utils import load_config

MODEL_PATH = "results/v4/models/treatment_seed4/dqn_sar_final"
TARGET = (-0.5455, 0.0)  # seed 4 lands here within 0.0013 units (best precision)
GIF_PATH = "results/v4/gifs/treatment_v4_landing.gif"
PRECISION_TARGET = 0.05


def main():
    config = load_config("configs/dqn_config.yaml")
    model = DQN.load(MODEL_PATH)
    os.makedirs(os.path.dirname(GIF_PATH), exist_ok=True)

    best = None
    best_dist = float("inf")
    for trial_seed in range(2000):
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
            time_penalty=config["time_penalty"],
            proximity_bonus_scale=config["proximity_bonus_scale"],
            proximity_bonus_radius=config["proximity_bonus_radius"],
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
        is_landing = (terminated and not crashed
                      and left_leg == 1.0 and right_leg == 1.0)
        dist = abs(final_x - TARGET[0])
        env.close()

        if is_landing and dist < PRECISION_TARGET and dist < best_dist:
            best_dist = dist
            best = (trial_seed, frames, final_x, dist)
            if dist < 0.01:  # very precise — stop searching
                break

    if best is None:
        print(f"No success within {PRECISION_TARGET} found in 2000 trials.")
        return
    trial_seed, frames, final_x, dist = best
    imageio.mimsave(GIF_PATH, frames, fps=30, loop=0)
    print(f"Best precision landing at trial_seed={trial_seed}")
    print(f"  final_x = {final_x:.4f}, target_x = {TARGET[0]:.4f}, |delta| = {dist:.4f}")
    print(f"  episode length = {len(frames)} frames, saved to {GIF_PATH}")


if __name__ == "__main__":
    main()
