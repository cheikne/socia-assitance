"""Common agent interface. Rewards passed to agents are *normalized* by the
account's mean reward over its pre-history (r / r_hist), which a real
deployment also knows from past posts — this makes one set of
hyper-parameters work for accounts of any size."""

from abc import ABC, abstractmethod

import numpy as np

from app.rl.sim.bandit_env import Context


class Agent(ABC):
    name: str = "agent"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def warm_start(self, history: list[tuple[Context, int, float]]) -> None:
        """Learn from the account's past posts (context, action, normalized reward)."""
        for ctx, action, reward in history:
            self.update(ctx, action, reward)

    @abstractmethod
    def act(self, ctx: Context) -> tuple[int, float | None]:
        """Return (action, propensity). Propensity = probability this agent
        had of choosing that action (None when not available in closed form)."""

    def update(self, ctx: Context, action: int, reward: float) -> None:  # noqa: B027
        pass

    def _argmax(self, scores: np.ndarray, mask: np.ndarray) -> tuple[int, int]:
        """Random tie-breaking argmax over allowed actions → (action, n_ties)."""
        scores = np.where(mask, scores, -np.inf)
        best = np.flatnonzero(scores == scores.max())
        return int(self.rng.choice(best)), len(best)
