"""
Smoke check for the v2 shaping_scale rebalance.

Two parts:
  PART 1: Load the existing (v1) seed-0 treatment model and run one full
          episode through the NEW wrapper. The model was trained on v1
          shaping — we are NOT testing the model's performance. We are
          verifying the wrapper change does not crash and that the info
          dict now contains the diagnostic keys.
  PART 2: Run 200 random-action steps with the new wrapper. Print the
          reward breakdown per step. Confirm shaping_scaled ~= 0.3 *
          shaping_raw and that fuel/terminal components are unchanged.
"""

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN

from src.survivor_wrapper import SurvivorRescueWrapper
from src.utils import load_config


def make_env(config):
    base_env = gym.make("LunarLander-v3")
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
    )


def main():
    config = load_config("configs/dqn_config.yaml")
    print(f"Loaded config.")
    print(f"  shaping_scale      = {config['shaping_scale']}")
    print(f"  landing_bonus      = {config['landing_bonus']}")
    print(f"  crash_penalty      = {config['crash_penalty']}")
    print(f"  main_engine_cost   = {config['main_engine_cost']}")
    print(f"  side_engine_cost   = {config['side_engine_cost']}")

    # -----------------------------------------------------------------
    # PART 1: Load v1 model, run 1 episode with NEW wrapper
    # -----------------------------------------------------------------
    print("\n" + "=" * 74)
    print("PART 1: Load v1 seed-0 treatment model, run 1 episode with NEW wrapper")
    print("=" * 74)

    env = make_env(config)
    model = DQN.load("results/models/treatment_seed0/dqn_sar_final")

    obs, info = env.reset(seed=0)
    assert obs.shape == (10,), f"Expected obs shape (10,), got {obs.shape}"

    total_reward = 0.0
    total_shaping_raw = 0.0
    total_shaping_scaled = 0.0
    total_fuel = 0.0
    total_terminal = 0.0
    steps = 0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        total_reward += r
        total_shaping_raw += info["shaping_raw"]
        total_shaping_scaled += info["shaping_scaled"]
        total_fuel += info["fuel_cost"]
        total_terminal += info["terminal_reward"]
        steps += 1

        # Verify info dict has diagnostic keys
        for key in ("shaping_raw", "shaping_scaled", "fuel_cost",
                    "terminal_reward", "total_reward"):
            assert key in info, f"Missing diagnostic key: {key}"

        if term or trunc:
            break

    print(f"  Episode length:          {steps} steps")
    print(f"  Cumulative reward:       {total_reward:.3f}")
    print(f"  Cumulative shaping_raw:  {total_shaping_raw:.3f}")
    print(f"  Cumulative shaping_scaled: {total_shaping_scaled:.3f} "
          f"(expect {config['shaping_scale']} * raw = {config['shaping_scale'] * total_shaping_raw:.3f})")
    print(f"  Cumulative fuel_cost:    {total_fuel:.3f}")
    print(f"  Cumulative terminal:     {total_terminal:+.1f}")
    print(f"  Sanity: scaled+fuel+terminal = {total_shaping_scaled + total_fuel + total_terminal:.3f} "
          f"(should match cumulative reward)")

    env.close()
    print("  [OK] Wrapper integration works, info dict has diagnostics, no crashes.")

    # -----------------------------------------------------------------
    # PART 2: 200 random-action steps, per-step breakdown
    # -----------------------------------------------------------------
    print("\n" + "=" * 74)
    print("PART 2: 200 random-action steps, per-step reward breakdown")
    print("=" * 74)

    env = make_env(config)
    obs, _ = env.reset(seed=123)

    header = f"{'step':>4} {'act':>3} {'shap_raw':>10} {'shap_scaled':>12} {'fuel':>7} {'term':>6} {'total':>10}"
    print(header)
    print("-" * len(header))

    ratios = []
    total_steps = 0
    episodes = 0
    # Print every step for the first 15, then every 10th, and any terminal step
    for step in range(200):
        action = env.action_space.sample()
        obs, r, term, trunc, info = env.step(action)
        total_steps += 1

        show = (step < 15) or (step % 20 == 0) or term or trunc
        if show:
            print(f"{step:>4} {int(action):>3} {info['shaping_raw']:>10.4f} "
                  f"{info['shaping_scaled']:>12.4f} {info['fuel_cost']:>7.4f} "
                  f"{info['terminal_reward']:>+6.1f} {info['total_reward']:>10.4f}")

        if abs(info['shaping_raw']) > 1e-9:
            ratios.append(info['shaping_scaled'] / info['shaping_raw'])

        if term or trunc:
            episodes += 1
            print(f"     (terminated={term}, truncated={trunc} at step {step + 1} — resetting)")
            obs, _ = env.reset(seed=123 + episodes)

    print()
    print(f"  Total steps:  {total_steps}, episodes completed: {episodes}")
    if ratios:
        arr = np.array(ratios)
        print(f"  shaping_scaled / shaping_raw statistics (over {len(arr)} non-zero samples):")
        print(f"    mean: {arr.mean():.6f}   (expect {config['shaping_scale']:.4f})")
        print(f"    std:  {arr.std():.2e}    (expect ~0)")
        print(f"    min:  {arr.min():.6f}")
        print(f"    max:  {arr.max():.6f}")

        if abs(arr.mean() - config['shaping_scale']) < 1e-6 and arr.std() < 1e-6:
            print("  [OK] Scaled shaping is exactly shaping_scale * raw shaping.")
        else:
            print("  [FAIL] Ratio does not match shaping_scale.")

    env.close()
    print("\nSmoke check complete.")


if __name__ == "__main__":
    main()
