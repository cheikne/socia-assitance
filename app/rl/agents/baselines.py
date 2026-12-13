"""Baselines (docs/rl_spec.md §7): (a) random, (b) fixed peak-hours rule,
(c) the account's own habit, (d) greedy on average reward, (e) ε-greedy."""

import numpy as np

from app.rl.actions import ACTION_BLOCK, ACTION_DAY, ACTION_FORMAT, N_ACTIONS
from app.rl.agents.base import Agent
from app.rl.sim.bandit_env import Context


class RandomAgent(Agent):
    name = "random"

    def act(self, ctx: Context) -> tuple[int, float]:
        allowed = np.flatnonzero(ctx.mask)
        return int(self.rng.choice(allowed)), 1 / len(allowed)


class PeakHoursAgent(Agent):
    """Generic advice: Tue–Thu evening, in the account's usual format."""

    name = "peak_hours"
    PEAK = (ACTION_DAY >= 1) & (ACTION_DAY <= 3) & (ACTION_BLOCK == 3)

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.format_counts = np.zeros(2)

    def update(self, ctx: Context, action: int, reward: float) -> None:
        self.format_counts[ACTION_FORMAT[action]] += 1

    def act(self, ctx: Context) -> tuple[int, float]:
        usual = int(np.argmax(self.format_counts))
        candidates = np.flatnonzero(self.PEAK & ctx.mask & (ACTION_FORMAT == usual))
        if len(candidates) == 0:  # usual format not allowed → any format at peak
            candidates = np.flatnonzero(self.PEAK & ctx.mask)
        return int(self.rng.choice(candidates)), 1 / len(candidates)


class HabitAgent(Agent):
    """Keeps posting like the creator did before (empirical distribution of
    past actions). Learns nothing from rewards."""

    name = "habit"

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.counts = np.zeros(N_ACTIONS)
        self.frozen = False

    def warm_start(self, history) -> None:
        super().warm_start(history)
        self.frozen = True

    def update(self, ctx: Context, action: int, reward: float) -> None:
        if not self.frozen:
            self.counts[action] += 1

    def act(self, ctx: Context) -> tuple[int, float]:
        weights = np.where(ctx.mask, self.counts + 1e-3, 0.0)
        probs = weights / weights.sum()
        action = int(self.rng.choice(N_ACTIONS, p=probs))
        return action, float(probs[action])


class GreedyAgent(Agent):
    """Per-action sample mean; untried actions get the overall mean (no
    optimism). epsilon = 0 → greedy (d), epsilon > 0 → ε-greedy (e)."""

    def __init__(self, epsilon: float = 0.0, seed: int = 0):
        super().__init__(seed)
        self.epsilon = epsilon
        self.name = "greedy" if epsilon == 0 else f"eps_greedy_{epsilon:g}"
        self.sums = np.zeros(N_ACTIONS)
        self.counts = np.zeros(N_ACTIONS)

    def update(self, ctx: Context, action: int, reward: float) -> None:
        self.sums[action] += reward
        self.counts[action] += 1

    def act(self, ctx: Context) -> tuple[int, float]:
        overall = self.sums.sum() / max(1.0, self.counts.sum())
        means = np.where(self.counts > 0, self.sums / np.maximum(self.counts, 1), overall)
        n_allowed = int(ctx.mask.sum())
        greedy, n_ties = self._argmax(means, ctx.mask)
        if self.rng.random() < self.epsilon:
            action = int(self.rng.choice(np.flatnonzero(ctx.mask)))
        else:
            action = greedy
        allowed_scores = np.where(ctx.mask, means, -np.inf)
        is_greedy = allowed_scores[action] == allowed_scores.max()
        propensity = self.epsilon / n_allowed + (1 - self.epsilon) * (is_greedy / n_ties)
        return action, float(propensity)
