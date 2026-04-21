"""
SurvivorRescueWrapper — Custom Gymnasium wrapper for the SAR Drone task.

Modifies LunarLander-v3 to simulate a search-and-rescue scenario where the
drone must land near a randomly placed survivor rather than at the origin.

Key design decisions:
- Single-phase MDP: one policy learns both navigation and landing.
- Observation space extended from 8 to 10 dims with relative target offset.
- Full reward control: the wrapper computes the entire per-step reward.
  The base env's per-step reward is discarded on non-terminal steps.
  On a base-env-terminated step we keep the base env's terminal scalar
  (the +/-100 game-over reward) so that landing/crash detection stays
  authoritative.

Reward shaping (Lecture 5, slide 75 — potential-based shaping, Ng et al. 1999):
  Phi(s) = -100 * dist(lander, survivor)
           -100 * sqrt(vx^2 + vy^2)
           -100 * abs(angle)
           +10  * left_leg + 10 * right_leg

  shaping_delta = Phi(s') - Phi(s)
  Per terminal-state convention, Phi(s_terminal) := 0, so the cumulative
  shaping over any complete episode telescopes to -Phi(s_initial), giving
  the same total shaping mass to every policy that finishes — the agent
  is never rewarded just for staying alive.

v3 reward formula (per step):
  reward = shaping_scale * (Phi(s') - Phi(s))      # dense gradient toward survivor
         + fuel_cost                                # -0.30 main, -0.03 side
         + time_penalty       (non-terminal only)   # -0.25 per step
         + terminal_reward    (terminated only)     # base env's ±100

  shaping_scale = 0.1 (v3, was 0.3 in v2 and 1.0 in v1)
  time_penalty = -0.25 (v3 addition; was 0 in v1/v2)

  These changes target the v2 hovering pathology: a 1000-step timeout now
  costs ~ -250 from time_penalty alone, while a competent ~300-step landing
  nets +100 (terminal) - 75 (time) + ~15 (cumulative shaping) ~ +40.
"""

import math
import gymnasium as gym
import numpy as np
from gymnasium import spaces


class SurvivorRescueWrapper(gym.Wrapper):
    """Wraps LunarLander-v3 to add a random survivor target position.

    Observation space: (10,) float32
        Dims 0-7: base LunarLander obs (x, y, vx, vy, angle, angular_vel, left_leg, right_leg)
        Dim 8:  target_x - lander_x  (relative horizontal offset to survivor)
        Dim 9:  target_y - lander_y  (relative vertical offset to survivor)
    """

    def __init__(self, env, target_x_range=(-1.0, 1.0),
                 distance_coeff=-100.0, speed_coeff=-100.0,
                 angle_coeff=-100.0, leg_coeff=10.0,
                 main_engine_cost=0.30, side_engine_cost=0.03,
                 crash_penalty=-100.0, landing_bonus=100.0,
                 shaping_scale=0.1, time_penalty=-0.25,
                 proximity_bonus_scale=100.0,
                 proximity_bonus_radius=0.5):
        """Initialize the wrapper.

        Args:
            env: Base LunarLander-v3 Gymnasium environment.
            target_x_range: (min, max) for uniform sampling of survivor x-position.
            distance_coeff: Coefficient for distance-to-survivor shaping term.
            speed_coeff: Coefficient for velocity penalty shaping term.
            angle_coeff: Coefficient for angle penalty shaping term.
            leg_coeff: Coefficient for leg contact bonus shaping term.
            main_engine_cost: Per-step fuel cost when main engine fires (action=2).
            side_engine_cost: Per-step fuel cost when side engines fire (action=1,3).
            crash_penalty: Retained for API compat; not used directly because
                the v3 wrapper passes through the base env's terminal scalar.
            landing_bonus: Retained for API compat; same reason as crash_penalty.
            shaping_scale: Multiplier on the per-step shaping delta. v3 default
                0.1 (vs 0.3 in v2, 1.0 in v1) to keep cumulative shaping small
                relative to the +/-100 terminal reward.
            time_penalty: Constant negative reward applied on every NON-terminal
                step. v3 addition. -0.25 makes a 1000-step timeout cost ~-250,
                strongly discouraging the v2 hovering pathology.
            proximity_bonus_scale: v4 addition. Scale of the linearly-decaying
                proximity bonus added to the terminal reward when the agent
                LANDS (terminated and base_reward > 0). Bonus formula:
                  proximity_bonus_scale * max(0, 1 - distance / proximity_bonus_radius)
                The base env's +100 landing reward is position-agnostic, so
                without this term the agent learned WHERE to fly but landed
                anywhere "good enough." A 100-point peak bonus is worth
                ~400 steps of time_penalty, justifying significant precision
                effort. Set to 0 to disable (e.g. for the baseline condition).
            proximity_bonus_radius: Distance at which the bonus drops to 0.
                Default 0.5 means landing within 0.5 units of the survivor
                gets some bonus, scaling linearly to the peak at distance 0.
        """
        super().__init__(env)

        self.target_x_range = target_x_range
        self.distance_coeff = distance_coeff
        self.speed_coeff = speed_coeff
        self.angle_coeff = angle_coeff
        self.leg_coeff = leg_coeff
        self.main_engine_cost = main_engine_cost
        self.side_engine_cost = side_engine_cost
        self.crash_penalty = crash_penalty
        self.landing_bonus = landing_bonus
        self.shaping_scale = shaping_scale
        self.time_penalty = time_penalty
        self.proximity_bonus_scale = proximity_bonus_scale
        self.proximity_bonus_radius = proximity_bonus_radius

        # Extend observation space from 8 to 10 dimensions.
        # Dims 8-9 are relative offsets (target - lander), bounded to [-3, 3].
        low = np.concatenate([self.observation_space.low, np.array([-3.0, -3.0], dtype=np.float32)])
        high = np.concatenate([self.observation_space.high, np.array([3.0, 3.0], dtype=np.float32)])
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # State variables set in reset()
        self.target_x = 0.0
        self.target_y = 0.0
        self.prev_shaping = None

    def reset(self, *, seed=None, options=None, target_pos=None):
        """Reset the environment and sample a new survivor position.

        Args:
            seed: Optional seed for the base env reset.
            options: Optional dict passed to base env reset.
            target_pos: Optional (x, y) tuple to fix the survivor position
                        (used during evaluation with the held-out target set).
        """
        base_obs, info = self.env.reset(seed=seed, options=options)

        if target_pos is not None:
            self.target_x, self.target_y = target_pos
        else:
            self.target_x = self.np_random.uniform(
                self.target_x_range[0], self.target_x_range[1]
            )
            self.target_y = 0.0  # Ground altitude

        self.prev_shaping = None

        extended_obs = self._extend_obs(base_obs)
        return extended_obs, info

    def _phi(self, x, y, vx, vy, angle, left_leg, right_leg):
        """Compute the shaping potential Phi(s).

        Same structural form as the base env's shaping potential, but with the
        distance term redirected to the survivor (treatment) instead of (0, 0).
        Subclasses (e.g. BaselineWrapper) override this to point at a different
        reference point while keeping the velocity / angle / leg-contact terms
        identical, so the experimental contrast is exactly the shaping target.
        """
        dx = x - self.target_x
        dy = y - self.target_y
        return (
            self.distance_coeff * math.sqrt(dx * dx + dy * dy)
            + self.speed_coeff * math.sqrt(vx * vx + vy * vy)
            + self.angle_coeff * abs(angle)
            + self.leg_coeff * left_leg
            + self.leg_coeff * right_leg
        )

    def step(self, action):
        """Take a step and compute the v3 reward.

        Reward structure:
          non-terminal: shaping_scale * (Phi(s') - Phi(s)) + fuel_cost + time_penalty
          terminated:   shaping_scale * (0 - Phi(s_prev))  + fuel_cost + base_env_reward
          truncated:    shaping_scale * (0 - Phi(s_prev))  + fuel_cost
                        (no terminal scalar — TimeLimit truncations are not a
                         landing or crash event from the base env's perspective)

        On any terminal step (terminated OR truncated) the shaping potential at
        the new state is taken to be 0 by the standard potential-based-shaping
        convention. This makes cumulative shaping over an episode telescope to
        -Phi(s_initial), removing any incentive to prolong the episode just to
        accumulate shaping reward.

        Returns:
            extended_obs, reward, terminated, truncated, info
        """
        base_obs, base_reward, terminated, truncated, info = self.env.step(action)

        x = float(base_obs[0])
        y = float(base_obs[1])
        vx = float(base_obs[2])
        vy = float(base_obs[3])
        angle = float(base_obs[4])
        left_leg = float(base_obs[6])
        right_leg = float(base_obs[7])

        is_terminal = bool(terminated or truncated)

        # Phi(s'). Terminal convention: Phi := 0 (Ng et al. 1999, Lecture 5).
        if is_terminal:
            phi_current = 0.0
        else:
            phi_current = self._phi(x, y, vx, vy, angle, left_leg, right_leg)

        # Shaping delta. None on the first step after reset.
        if self.prev_shaping is None:
            shaping_raw = 0.0
        else:
            shaping_raw = phi_current - self.prev_shaping
        self.prev_shaping = phi_current

        shaping_scaled = self.shaping_scale * shaping_raw

        # Fuel cost — recompute from action because the base env zeros its
        # per-step reward (including fuel) on terminated steps.
        fuel_cost = 0.0
        if action == 2:        # Main engine
            fuel_cost = -self.main_engine_cost
        elif action in (1, 3): # Side engines
            fuel_cost = -self.side_engine_cost

        # Time penalty applies only to non-terminal steps. On terminal steps,
        # the terminal scalar (+/-100) and the shaping-to-zero delta carry the
        # signal; an additional time_penalty would just blur the boundary.
        time_pen = 0.0 if is_terminal else self.time_penalty

        # Terminal reward: trust the base env's scalar when it terminated the
        # episode (it's exactly +100 for a safe landing or -100 for a crash,
        # per the LunarLander-v3 source). On TimeLimit truncation the base env
        # did NOT end the episode so its scalar is just shaping+fuel noise; we
        # skip it.
        if terminated:
            terminal_reward = float(base_reward)
        else:
            terminal_reward = 0.0

        # v4: Proximity bonus on successful landings. The base env's +100
        # landing scalar is position-agnostic (rewards any soft touchdown),
        # so without this term the agent learns WHERE to fly but not HOW
        # PRECISELY to land. We add a linearly-decaying bonus peaking at the
        # survivor and zeroing out beyond proximity_bonus_radius. Crashes
        # (negative base_reward) and truncations get NO bonus.
        proximity_bonus = 0.0
        if terminated and base_reward > 0 and self.proximity_bonus_scale > 0:
            dx_t = x - self.target_x
            dy_t = y - self.target_y
            distance_at_touchdown = math.sqrt(dx_t * dx_t + dy_t * dy_t)
            proximity_bonus = self.proximity_bonus_scale * max(
                0.0, 1.0 - distance_at_touchdown / self.proximity_bonus_radius
            )
            terminal_reward += proximity_bonus

        reward = shaping_scaled + fuel_cost + time_pen + terminal_reward

        # Diagnostics for smoke check, trajectory CSV, and TensorBoard.
        # Both flat keys (back-compat with v2 evaluate.py trajectory logger)
        # and a nested dict per the v3 spec.
        components = {
            "shaping_raw": float(shaping_raw),
            "shaping_scaled": float(shaping_scaled),
            "fuel_cost": float(fuel_cost),
            "time_penalty": float(time_pen),
            "terminal_reward": float(terminal_reward),
            "proximity_bonus": float(proximity_bonus),
            "total_reward": float(reward),
        }
        info["shaping_raw"] = components["shaping_raw"]
        info["shaping_scaled"] = components["shaping_scaled"]
        info["fuel_cost"] = components["fuel_cost"]
        info["time_penalty"] = components["time_penalty"]
        info["terminal_reward"] = components["terminal_reward"]
        info["proximity_bonus"] = components["proximity_bonus"]
        info["total_reward"] = components["total_reward"]
        info["reward_components"] = components

        extended_obs = self._extend_obs(base_obs)
        return extended_obs, reward, terminated, truncated, info

    def _extend_obs(self, base_obs):
        """Append relative survivor offset to the base observation.

        Relative offset (target_x - lander_x, target_y - lander_y) gives the
        agent a translation-invariant representation of where the survivor is
        relative to itself, which generalizes across different survivor
        locations under function approximation (Lecture 5).
        """
        rel_x = self.target_x - base_obs[0]
        rel_y = self.target_y - base_obs[1]
        return np.concatenate([base_obs, [rel_x, rel_y]]).astype(np.float32)

    def _is_crashed(self):
        """Detect whether the lander crashed (as opposed to landing successfully).

        Used by evaluate.py for success-rate computation. The base
        LunarLander-v3 sets self.game_over = True when the lander contacts the
        ground at excessive velocity or angle. On a successful landing,
        game_over remains False and termination comes from the legs-on-ground
        + body-asleep check.
        """
        base_env = self.env.unwrapped
        return getattr(base_env, "game_over", False)
