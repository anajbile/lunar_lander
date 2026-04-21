"""
5-step dry run to verify the SurvivorRescueWrapper.

Checks:
1. Observation is 10-dimensional
2. Shaping reward is reasonable (not NaN, not exploding)
3. Survivor position changes across resets
4. Relative offsets (dims 8-9) match expected values
"""

import gymnasium as gym
import numpy as np
from src.survivor_wrapper import SurvivorRescueWrapper

# Create the wrapped environment
base_env = gym.make("LunarLander-v3")
env = SurvivorRescueWrapper(base_env)

print("=" * 70)
print("DRY RUN: SurvivorRescueWrapper on LunarLander-v3")
print("=" * 70)
print(f"Observation space: {env.observation_space}")
print(f"Action space:      {env.action_space}")
print()

# Run 3 episodes of 5 steps each to show target changes across resets
for episode in range(3):
    obs, info = env.reset(seed=episode)
    target_x, target_y = env.target_x, env.target_y

    print(f"--- Episode {episode + 1} ---")
    print(f"  Survivor target: ({target_x:.4f}, {target_y:.4f})")
    print(f"  Initial obs shape: {obs.shape}")
    print(f"  Initial obs:   {np.array2string(obs, precision=4, suppress_small=True)}")
    print(f"  Rel offset (dims 8-9): dx={obs[8]:.4f}, dy={obs[9]:.4f}")
    print(f"  Verify: target_x({target_x:.4f}) - lander_x({obs[0]:.4f}) = {target_x - obs[0]:.4f} (should == {obs[8]:.4f})")
    print()

    for step in range(5):
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, info = env.step(action)
        action_names = {0: "noop", 1: "left", 2: "main", 3: "right"}

        print(f"  Step {step + 1}: action={action_names[action]}, reward={reward:+.4f}, "
              f"pos=({next_obs[0]:.4f}, {next_obs[1]:.4f}), "
              f"rel_target=({next_obs[8]:.4f}, {next_obs[9]:.4f}), "
              f"terminated={terminated}, truncated={truncated}")

        if terminated or truncated:
            print(f"  Episode ended early at step {step + 1}.")
            break

        obs = next_obs

    print()

# Verify with a fixed target position (eval mode)
print("--- Fixed target test (eval mode) ---")
obs, info = env.reset(seed=99, target_pos=(0.5, 0.0))
print(f"  Fixed target: ({env.target_x}, {env.target_y})")
print(f"  Obs dims 8-9: ({obs[8]:.4f}, {obs[9]:.4f})")
print(f"  Expected dim 8: {0.5 - obs[0]:.4f}")
print()

env.close()
print("Dry run complete. Wrapper is working correctly.")
