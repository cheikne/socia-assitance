"""Sequential posting environment (docs/rl_spec.md §5), Gymnasium API.

One simulated account over `weeks` weeks. Each step is one 6-hour slot (28
per week, starting Monday night). New content becomes ready at random (on
average `arrivals_per_week` posts per week) and waits in a queue (capped:
content left waiting too long goes stale and is dropped). At each step the
agent chooses:

    0 = WAIT,  1 = POST long,  2 = POST short     (POST needs a queued item)

A post's reward is its engagement per follower (as in the bandit setting),
with the engagement rate multiplied by the fatigue factor of the account's
recent posting history, minus an optional per-post cost λ. WAIT earns 0.

Account, slot/format preferences, noise and common random numbers all come
from BanditSim, so the two settings are directly comparable. Reward delay
(48h in reality) is not modelled: the reward arrives with the post.
"""

import gymnasium as gym
import numpy as np

from app.rl.actions import N_BLOCKS, N_SLOTS, encode
from app.rl.sim.bandit_env import BanditSim
from app.rl.sim.fatigue import Fatigue
from app.rl.sim.params import SimParams

WAIT = 0
STEPS_PER_WEEK = N_SLOTS
HOURS_PER_STEP = 6
MAX_GAP_H = 14 * 24  # gaps longer than two weeks are all "long ago"


class PostingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        params: SimParams,
        seed: int,
        fatigue: Fatigue,
        weeks: int = 12,
        arrivals_per_week: float = 3.5,
        queue_cap: int = 5,
        post_cost: float = 0.0,
        n_history: int = 20,
    ):
        self.params, self.seed_, self.fatigue = params, seed, fatigue
        self.horizon = weeks * STEPS_PER_WEEK
        self.queue_cap, self.post_cost = queue_cap, post_cost
        self.sim = BanditSim(params, seed=seed, horizon=self.horizon, n_history=n_history)
        rng = np.random.default_rng([seed, 5])
        self._arrivals = rng.random(self.horizon) < arrivals_per_week / STEPS_PER_WEEK
        # Reference for normalized metrics: true expected reward of one post
        # made the creator's usual way (no fatigue).
        self.reference = self.sim.habit_reference()
        self.action_space = gym.spaces.Discrete(3)
        # [day, block, queue, hours since last post, posts in last 48h, posts in last 7d, z_title, z_tags]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float64)

    # ---- helpers ---------------------------------------------------------------

    def slot(self, t: int) -> int:
        return t % N_SLOTS

    def _hours_since_posts(self) -> np.ndarray:
        return np.array([(self.t - p) * HOURS_PER_STEP for p in self.post_steps
                         if (self.t - p) * HOURS_PER_STEP <= MAX_GAP_H])

    def _obs(self) -> np.ndarray:
        gaps = self._hours_since_posts()
        slot = self.slot(min(self.t, self.horizon - 1))
        z = self.sim.context(min(self.t, self.horizon - 1)).z
        return np.array([
            slot // N_BLOCKS, slot % N_BLOCKS, self.queue,
            gaps.min() if len(gaps) else MAX_GAP_H,
            (gaps < 48).sum(), (gaps < 168).sum(), z[0], z[1],
        ], dtype=np.float64)

    # ---- Gymnasium API -----------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.queue = 1
        self.post_steps: list[int] = []
        self.totals = {"reward": 0.0, "expected": 0.0, "posts": 0, "views": 0.0,
                       "dropped": 0, "invalid": 0}
        return self._obs(), {}

    def step(self, action: int):
        info = {"posted": False}
        reward = 0.0
        if action != WAIT:
            if self.queue == 0:
                self.totals["invalid"] += 1  # nothing to post → treated as WAIT
            else:
                factor = self.fatigue.factor(self._hours_since_posts())
                out = self.sim.step(self.t, encode(self.slot(self.t), action - 1), rate_multiplier=factor)
                reward = out.reward - self.post_cost * self.reference
                self.queue -= 1
                self.post_steps.append(self.t)
                self.totals["reward"] += out.reward
                self.totals["expected"] += out.expected
                self.totals["posts"] += 1
                self.totals["views"] += out.expected_views
                info.update(posted=True, fatigue=factor, expected=out.expected, outcome=out)
        if self._arrivals[self.t]:
            if self.queue >= self.queue_cap:
                self.totals["dropped"] += 1
            else:
                self.queue += 1
        self.t += 1
        terminated = self.t >= self.horizon
        return self._obs(), reward, terminated, False, info

    # ---- for agents ----------------------------------------------------------------

    def history(self):
        """The account's 20 past posts (habit), for warm-starting value models."""
        return self.sim.history()

    def true_values(self, t: int) -> np.ndarray:
        """True expected reward of POST long / POST short at step t, ignoring
        fatigue — for the informed reference policy only."""
        mu = self.sim.expected_rewards(t, self.sim.context(t).z)
        s = self.slot(t)
        return np.array([mu[encode(s, 0)], mu[encode(s, 1)]])
