"""
v4 smoke test — verify the proximity bonus.

PART A: Synthetic verification of the bonus formula at fixed distances.
PART B: 50 random-action episodes (random rarely lands, mostly crashes;
        confirms crashes show bonus = 0).
PART C: 100 episodes from a trained v3 treatment policy through the new
        wrapper. v3 lands ~10-15% of the time, so we'll capture a handful
        of landings with varying distances and verify the bonus formula
        on real terminal states.

For each landing observed, prints:
  episode, distance_to_survivor, base_terminal_reward,
  proximity_bonus, total_terminal_reward
"""

import math
import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN

from src.survivor_wrapper import SurvivorRescueWrapper
from src.utils import load_config


def make_env(config, proximity_bonus_scale=None):
    base_env = gym.make("LunarLander-v3")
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


def expected_bonus(dist, scale, radius):
    return scale * max(0.0, 1.0 - dist / radius)


def part_a(config):
    print("=" * 78)
    print("PART A: Synthetic formula check")
    print("=" * 78)
    scale = config["proximity_bonus_scale"]
    radius = config["proximity_bonus_radius"]
    print(f"  scale = {scale}, radius = {radius}")
    print(f"  formula: bonus = {scale} * max(0, 1 - dist/{radius})")
    print()
    print(f"  {'distance':>10} {'expected bonus':>15} {'total terminal (base+bonus)':>30}")
    print(f"  {'-'*10} {'-'*15} {'-'*30}")
    for d in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.51, 0.7, 1.0]:
        b = expected_bonus(d, scale, radius)
        print(f"  {d:>10.3f} {b:>15.2f} {100 + b:>30.2f}")


def run_episodes(env, policy_fn, n_episodes, seed_base, label):
    """Run n_episodes and collect (episode_idx, terminated, truncated, distance,
    base_reward, info_at_terminal_step). policy_fn(obs) -> action."""
    landings = []
    crashes = []
    truncs = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        target_x, target_y = env.target_x, env.target_y
        last_obs = obs
        steps = 0
        while True:
            action = policy_fn(last_obs)
            new_obs, r, term, trunc, info = env.step(action)
            steps += 1
            if term or trunc:
                # Distance at terminal step = current lander pos vs target
                lx = float(new_obs[0])
                ly = float(new_obs[1])
                dist = math.sqrt((lx - target_x)**2 + (ly - target_y)**2)
                # base_reward = base env's reward this step (not directly returned
                # since wrapper replaces it, but we know: terminated=True ->
                # base reward was +/-100; we can infer from terminal_reward,
                # which the wrapper set to base_reward BEFORE adding bonus).
                # The wrapper exposes proximity_bonus separately; terminal_reward
                # in info is base_reward + proximity_bonus.
                proximity_bonus = info["proximity_bonus"]
                terminal_total = info["terminal_reward"]
                base_terminal = terminal_total - proximity_bonus
                record = (ep, steps, dist, base_terminal, proximity_bonus, terminal_total)
                if term:
                    if base_terminal > 0:
                        landings.append(record)
                    else:
                        crashes.append(record)
                else:
                    truncs.append(record)
                break
            last_obs = new_obs
    return landings, crashes, truncs


def part_b(config):
    print("\n" + "=" * 78)
    print("PART B: 50 random-action episodes")
    print("=" * 78)
    env = make_env(config)
    rng = np.random.default_rng(7)
    policy = lambda obs: int(rng.integers(0, 4))
    landings, crashes, truncs = run_episodes(env, policy, 50, seed_base=1000,
                                             label="random")
    env.close()
    print(f"  outcomes: landings={len(landings)}, crashes={len(crashes)}, "
          f"truncations={len(truncs)}")
    if crashes:
        print(f"\n  Sample crashes (should all show proximity_bonus = 0):")
        print(f"  {'ep':>3} {'steps':>6} {'distance':>9} {'base_term':>10} "
              f"{'bonus':>8} {'total':>8}")
        for rec in crashes[:5]:
            ep, steps, dist, base_t, bonus, total = rec
            print(f"  {ep:>3} {steps:>6} {dist:>9.4f} {base_t:>10.2f} "
                  f"{bonus:>8.2f} {total:>8.2f}")
    if landings:
        print(f"\n  Random-policy LANDINGS (rare, but captured):")
        print(f"  {'ep':>3} {'steps':>6} {'distance':>9} {'base_term':>10} "
              f"{'bonus':>8} {'total':>8} {'expected':>9}")
        for rec in landings:
            ep, steps, dist, base_t, bonus, total = rec
            exp = expected_bonus(dist, config["proximity_bonus_scale"],
                                  config["proximity_bonus_radius"])
            print(f"  {ep:>3} {steps:>6} {dist:>9.4f} {base_t:>10.2f} "
                  f"{bonus:>8.2f} {total:>8.2f} {exp:>9.2f}")
    if truncs:
        print(f"\n  Truncations (should show proximity_bonus = 0):")
        print(f"  {'ep':>3} {'steps':>6} {'bonus':>8}")
        for rec in truncs[:3]:
            ep, steps, dist, base_t, bonus, total = rec
            print(f"  {ep:>3} {steps:>6} {bonus:>8.2f}")
    return landings, crashes, truncs


def part_c(config):
    print("\n" + "=" * 78)
    print("PART C: 100 episodes from v3 treatment seed-4 policy (best v3 model)")
    print("=" * 78)
    env = make_env(config)
    model = DQN.load("results/v3/models/treatment_seed4/dqn_sar_final")
    policy = lambda obs: int(model.predict(obs, deterministic=True)[0])
    landings, crashes, truncs = run_episodes(env, policy, 100, seed_base=2000,
                                             label="v3-policy")
    env.close()
    print(f"  outcomes: landings={len(landings)}, crashes={len(crashes)}, "
          f"truncations={len(truncs)}")
    if landings:
        print(f"\n  Per-landing breakdown (proximity bonus formula on real states):")
        print(f"  {'ep':>3} {'steps':>5} {'distance':>9} {'base_term':>10} "
              f"{'bonus':>8} {'total':>8} {'expected':>9} {'match?':>7}")
        scale = config["proximity_bonus_scale"]
        radius = config["proximity_bonus_radius"]
        any_mismatch = False
        for rec in landings:
            ep, steps, dist, base_t, bonus, total = rec
            exp = expected_bonus(dist, scale, radius)
            ok = abs(bonus - exp) < 1e-9
            if not ok:
                any_mismatch = True
            print(f"  {ep:>3} {steps:>5} {dist:>9.4f} {base_t:>10.2f} "
                  f"{bonus:>8.2f} {total:>8.2f} {exp:>9.2f} "
                  f"{'OK' if ok else 'FAIL':>7}")
        if not any_mismatch:
            print("\n  All proximity bonuses match formula exactly.")
        # Distribution of landing distances
        ds = [rec[2] for rec in landings]
        print(f"\n  Landing distance distribution (n={len(ds)}):")
        print(f"    min={min(ds):.4f}, median={float(np.median(ds)):.4f}, "
              f"max={max(ds):.4f}, mean={float(np.mean(ds)):.4f}")
        within_5 = sum(1 for d in ds if d < 0.05)
        within_10 = sum(1 for d in ds if d < 0.10)
        within_20 = sum(1 for d in ds if d < 0.20)
        within_50 = sum(1 for d in ds if d < 0.50)
        print(f"    landings within 0.05: {within_5}, 0.10: {within_10}, "
              f"0.20: {within_20}, 0.50: {within_50}")
    if crashes:
        nonzero_bonus_crashes = [r for r in crashes if r[4] != 0.0]
        print(f"\n  {len(crashes)} crashes; "
              f"{len(nonzero_bonus_crashes)} have nonzero bonus "
              f"({'OK if 0' if not nonzero_bonus_crashes else 'FAIL'})")


def main():
    config = load_config("configs/dqn_config.yaml")
    print(f"Loaded config:")
    print(f"  proximity_bonus_scale  = {config['proximity_bonus_scale']}")
    print(f"  proximity_bonus_radius = {config['proximity_bonus_radius']}")
    print(f"  shaping_scale          = {config['shaping_scale']}")
    print(f"  time_penalty           = {config['time_penalty']}")
    print()
    part_a(config)
    part_b(config)
    part_c(config)
    print("\nSmoke check complete.")


if __name__ == "__main__":
    main()
