"""Agents for the sequential posting problem (docs/rl_spec.md §5).

Division of labour:
- a per-account **value model** (the milestone-1 linear bandit, warm-started
  on the account's past posts) estimates how good the current slot is for
  each format, in units of the account's usual reward;
- a **posting policy** decides POST vs WAIT from that estimate, the content
  queue and the recent posting history. This is where the policies differ.

Policies: habit, weekday-evening rule, post-as-soon-as-ready, tuned
threshold on the slot-value estimate (a myopic bandit), tabular Q-learning,
DQN (app.rl.agents.dqn).

Slot values come from one of two sources: "true" (perfect estimates —
isolates the POST/WAIT decision) or "learned" (the bandit, realistic).
"""

import numpy as np

from app.rl.actions import ACTION_BLOCK, ACTION_DAY, ACTION_FORMAT, N_ACTIONS, N_SLOTS, encode
from app.rl.agents.linear import LinearUCB
from app.rl.sim.mdp_env import WAIT, PostingEnv

LOOKAHEAD = 8  # steps (2 days) the agents may peek at their own estimates


class TrueValues:
    """Perfect slot-value estimates (true expected reward, fatigue-free, in
    units of the account's usual post). Isolates the POST/WAIT decision from
    the slot-learning problem milestone 1 already studies."""

    def __init__(self, env: PostingEnv):
        self.r_hist = env.reference
        mu = env.sim.expected_rewards(0, np.zeros(2)) / env.reference
        self._slot_means = mu.reshape(N_SLOTS, 2)

    def current(self, env: PostingEnv, t: int) -> tuple[np.ndarray, np.ndarray]:
        v = env.true_values(t) / env.reference
        return v, v

    def best_upcoming(self, env: PostingEnv, t: int) -> float:
        slots = [(t + k) % N_SLOTS for k in range(1, LOOKAHEAD + 1)]
        return float(self._slot_means[slots].max())

    def update(self, *args) -> None:
        pass


class ValueModel:
    """Per-account bandit estimate of E[reward | slot, format], normalized by
    the account's mean past reward (1.0 = a typical post for this account)."""

    def __init__(self, env: PostingEnv, alpha: float = 0.5):
        history = env.history()
        rewards = [o.reward for *_, o in history]
        self.r_hist = max(float(np.mean(rewards)), 1 / env.sim.followers)
        self.model = LinearUCB(alpha, seed=env.seed_)
        self.model.warm_start([(ctx, a, o.reward / self.r_hist) for ctx, a, o in history])
        self._refresh()

    def _refresh(self) -> None:
        theta = self.model.theta
        self._slot_means = (self.model.phi(np.zeros(2)) @ theta).reshape(N_SLOTS, 2)  # z = 0 (future posts unknown)

    def current(self, env: PostingEnv, t: int) -> tuple[np.ndarray, np.ndarray]:
        """(mean, ucb) for [long, short] at step t with this post's features."""
        z = env.sim.context(t).z
        Phi = self.model.phi(z)
        idx = [encode(env.slot(t), 0), encode(env.slot(t), 1)]
        rows = Phi[idx]
        mean = rows @ self.model.theta
        width = np.sqrt(np.einsum("ij,jk,ik->i", rows, self.model.A_inv, rows))
        return mean, mean + self.model.alpha * width

    def best_upcoming(self, env: PostingEnv, t: int) -> float:
        slots = [(t + k) % N_SLOTS for k in range(1, LOOKAHEAD + 1)]
        return float(self._slot_means[slots].max())

    def update(self, env: PostingEnv, t: int, fmt: int, reward: float) -> None:
        ctx = env.sim.context(t)
        self.model.update(ctx, encode(env.slot(t), fmt), reward / self.r_hist)
        self._refresh()


VALUE_SOURCES = ("true", "learned")


class SeqAgent:
    name = "seq"
    learns_values = True
    value_source = "true"

    def begin(self, env: PostingEnv) -> None:
        self.vm = TrueValues(env) if self.value_source == "true" else ValueModel(env)

    def act(self, env: PostingEnv, obs: np.ndarray) -> int:
        raise NotImplementedError

    def observe(self, env, t, obs, action, reward, next_obs, info, done) -> None:
        if info.get("posted") and self.learns_values:
            self.vm.update(env, t, action - 1, info["outcome"].reward)

    def _post_best_format(self, env: PostingEnv, t: int) -> int:
        _, ucb = self.vm.current(env, t)
        return 1 + int(np.argmax(ucb))


# ---- fixed rules -----------------------------------------------------------------


class HabitPolicy(SeqAgent):
    """Posts when content is ready and the slot is one of the creator's usual
    slots (top slots covering 60% of their habit), in their usual format."""

    name = "habit"
    learns_values = False

    def begin(self, env):
        probs = env.sim.habit_probs()
        slot_mass = np.bincount(ACTION_DAY * 4 + ACTION_BLOCK, weights=probs, minlength=N_SLOTS)
        order = np.argsort(slot_mass)[::-1]
        keep = order[: int(np.searchsorted(np.cumsum(slot_mass[order]), 0.6)) + 1]
        self.usual_slots = set(keep.tolist())
        self.usual_format = int(np.argmax(np.bincount(ACTION_FORMAT, weights=probs)))

    def act(self, env, obs):
        return 1 + self.usual_format if obs[2] > 0 and env.slot(env.t) in self.usual_slots else WAIT


class WeekdayEveningPolicy(HabitPolicy):
    """Generic advice: post on weekday evenings (Mon–Fri, 18–24h)."""

    name = "peak_hours"

    def begin(self, env):
        super().begin(env)
        self.usual_slots = {d * 4 + 3 for d in range(5)}


# ---- bandit-based policies -----------------------------------------------------------


class ThresholdPolicy(SeqAgent):
    """Myopic bandit: post the ready content if the current slot's estimated
    value is at least θ (θ = 0: post as soon as content is ready). Blind to
    posting history — it never accounts for fatigue explicitly. θ is tuned
    per setting on separate accounts."""

    def __init__(self, theta: float, value_source: str = "true"):
        self.theta, self.value_source = theta, value_source
        self.name = "asap" if theta == 0 else "threshold"

    def act(self, env, obs):
        if obs[2] == 0:
            return WAIT
        mean, _ = self.vm.current(env, env.t)
        return self._post_best_format(env, env.t) if mean.max() >= self.theta else WAIT


# ---- tabular Q-learning ---------------------------------------------------------------

V_EDGES = (0.7, 0.9, 1.1, 1.3)          # current slot value (× usual)
GAP_EDGES = (12, 24, 48, 96)             # hours since last post
WEEK_EDGES = (1, 3, 5)                   # posts in the last 7 days
UP_EDGES = (0.95, 1.1)                   # best upcoming / current
STATE_SHAPE = (len(V_EDGES) + 1, 4, len(GAP_EDGES) + 1, len(WEEK_EDGES) + 1, len(UP_EDGES) + 1)


def tabular_state(agent: SeqAgent, env: PostingEnv, obs: np.ndarray, t: int) -> int:
    t = min(t, env.horizon - 1)
    mean, _ = agent.vm.current(env, t)
    v = float(mean.max())
    up = agent.vm.best_upcoming(env, t) / max(v, 1e-6)
    idx = (
        int(np.searchsorted(V_EDGES, v)), int(min(obs[2], 3)), int(np.searchsorted(GAP_EDGES, obs[3])),
        int(np.searchsorted(WEEK_EDGES, obs[5], side="right")), int(np.searchsorted(UP_EDGES, up)),
    )
    return int(np.ravel_multi_index(idx, STATE_SHAPE))


class QLearningPolicy(SeqAgent):
    """Tabular Q-learning over a discretized state (value bucket × queue ×
    time since last post × posts this week × upcoming-better bucket), 2
    actions (WAIT / POST in the value model's best format). One table is
    shared across accounts: it is trained on many simulated accounts, then
    keeps learning online on each evaluation account."""

    name = "q_learning"

    def __init__(self, lr: float = 0.1, gamma: float = 0.97, epsilon: float = 0.1,
                 value_source: str = "true", average_reward: bool = True, eta: float = 0.1,
                 seed: int = 0):
        """average_reward=True → differential Q-learning [Wan, Naik & Sutton,
        2021]: posting is a continuing task, so values are learned relative
        to the average reward per step ρ instead of discounted. With γ ≈ 1
        the discounted Q-values are ~30× larger than the POST-vs-WAIT
        difference and noise swamps it; discounting harder (γ = 0.97) makes
        waiting a day and a half cost ~17% of a post's value, so the agent
        learns to post everything at once. Both failure modes were observed."""
        self.value_source = value_source
        self.Q = np.zeros((int(np.prod(STATE_SHAPE)), 2))
        self.lr, self.gamma, self.epsilon = lr, gamma, epsilon
        self.average_reward, self.eta, self.rho = average_reward, eta, 0.0
        self.rng = np.random.default_rng(seed)

    def begin(self, env):
        super().begin(env)
        self._state = None

    def act(self, env, obs):
        self._state = tabular_state(self, env, obs, env.t)
        if obs[2] == 0:
            self._choice = 0
            return WAIT
        if self.rng.random() < self.epsilon:
            self._choice = int(self.rng.integers(2))
        else:
            q = self.Q[self._state]
            self._choice = int(self.rng.choice(np.flatnonzero(q == q.max())))
        return self._post_best_format(env, env.t) if self._choice == 1 else WAIT

    def observe(self, env, t, obs, action, reward, next_obs, info, done):
        super().observe(env, t, obs, action, reward, next_obs, info, done)
        r = reward / self.vm.r_hist
        s2 = tabular_state(self, env, next_obs, t + 1)
        next_value = self.Q[s2].max() if next_obs[2] > 0 else self.Q[s2, 0]
        if self.average_reward:
            delta = r - self.rho + next_value - self.Q[self._state, self._choice]
            self.rho += self.eta * self.lr * delta
        else:
            target = r + (0.0 if done else self.gamma * next_value)
            delta = target - self.Q[self._state, self._choice]
        self.Q[self._state, self._choice] += self.lr * delta


def run_episode(env: PostingEnv, agent: SeqAgent) -> dict:
    obs, _ = env.reset()
    agent.begin(env)
    done = False
    fatigue_sum = 0.0
    while not done:
        t = env.t
        action = agent.act(env, obs)
        next_obs, reward, done, _, info = env.step(action)
        agent.observe(env, t, obs, action, reward, next_obs, info, done)
        if info.get("posted"):
            fatigue_sum += info["fatigue"]
        obs = next_obs
    totals = dict(env.totals)
    weeks = env.horizon / 28
    return {
        "value": totals["expected"] / env.reference,       # in "usual posts" (habit-quality posts)
        "posts_per_week": totals["posts"] / weeks,
        "value_per_post": totals["expected"] / env.reference / max(totals["posts"], 1),
        "mean_fatigue": fatigue_sum / max(totals["posts"], 1),
        "views": totals["views"],
        "dropped": totals["dropped"],
    }


__all__ = [
    "TrueValues", "ValueModel", "VALUE_SOURCES", "HabitPolicy", "WeekdayEveningPolicy", "ThresholdPolicy",
    "QLearningPolicy", "run_episode", "N_ACTIONS",
]
