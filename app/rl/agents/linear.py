"""Linear contextual bandits with a shared weight vector over φ(z, a):

    E[r | z, a] ≈ θᵀ φ(z, a)

Ridge posterior: A = λI + Σ φφᵀ, b = Σ r φ, θ̂ = A⁻¹ b. A⁻¹ is kept up to date
with the Sherman–Morrison formula (O(d²) per update instead of O(d³)).

- LinUCB [Li et al., 2010]:   a = argmax θ̂ᵀφ + α √(φᵀ A⁻¹ φ)
- Linear Thompson sampling [Agrawal & Goyal, 2013]:
                              θ̃ ~ N(θ̂, v² A⁻¹),  a = argmax θ̃ᵀφ

Discounted variant (gamma < 1), for changing audiences: old observations are
down-weighted at every update, A ← γA + (1−γ)λI + φφᵀ, b ← γb + rφ, so the
effective memory is about 1/(1−γ) posts [cf. Russac et al., 2019].
"""

import numpy as np

from app.rl.agents.base import Agent
from app.rl.features import FEATURE_MAPS
from app.rl.sim.bandit_env import Context


class _LinearAgent(Agent):
    def __init__(self, features: str = "cell", lam: float = 1.0, gamma: float = 1.0, seed: int = 0):
        super().__init__(seed)
        self.features = features
        self.phi = FEATURE_MAPS[features]
        self.lam, self.gamma = lam, gamma
        d = self.phi(np.zeros(2)).shape[1]
        self.A = np.eye(d) * lam
        self.A_inv = np.eye(d) / lam
        self.b = np.zeros(d)

    def _suffix(self, features: str) -> str:
        return ("" if features == "cell" else f"_{features}") + ("" if self.gamma == 1 else f"_disc{self.gamma:g}")

    @property
    def theta(self) -> np.ndarray:
        return self.A_inv @ self.b

    def update(self, ctx: Context, action: int, reward: float) -> None:
        x = self.phi(ctx.z)[action]
        if self.gamma < 1:
            d = len(x)
            self.A = self.gamma * self.A + (1 - self.gamma) * self.lam * np.eye(d) + np.outer(x, x)
            self.A_inv = np.linalg.inv(self.A)
            self.b = self.gamma * self.b + reward * x
            return
        Ax = self.A_inv @ x
        self.A_inv -= np.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.A += np.outer(x, x)
        self.b += reward * x

    # Persistence for the app: per-account state stored as JSON.
    def state_dict(self) -> dict:
        return {"A": self.A.tolist(), "b": self.b.tolist(), "features": self.features}

    def load_state_dict(self, state: dict) -> None:
        assert state["features"] == self.features
        self.A = np.array(state["A"])
        self.A_inv = np.linalg.inv(self.A)
        self.b = np.array(state["b"])


class LinearUCB(_LinearAgent):
    def __init__(self, alpha: float = 1.0, features: str = "cell", lam: float = 1.0, gamma: float = 1.0, seed: int = 0):
        super().__init__(features, lam, gamma, seed)
        self.alpha = alpha
        self.name = f"linucb_a{alpha:g}" + self._suffix(features)

    def scores(self, ctx: Context) -> np.ndarray:
        Phi = self.phi(ctx.z)
        mean = Phi @ self.theta
        width = np.sqrt(np.einsum("ij,jk,ik->i", Phi, self.A_inv, Phi))
        return mean + self.alpha * width

    def act(self, ctx: Context) -> tuple[int, float]:
        action, n_ties = self._argmax(self.scores(ctx), ctx.mask)
        return action, 1.0 / n_ties


class LinearTS(_LinearAgent):
    def __init__(self, v: float = 0.5, features: str = "cell", lam: float = 1.0, gamma: float = 1.0, seed: int = 0):
        super().__init__(features, lam, gamma, seed)
        self.v = v
        self.name = f"lints_v{v:g}" + self._suffix(features)

    def sample_scores(self, ctx: Context) -> np.ndarray:
        cov = self.v**2 * (self.A_inv + self.A_inv.T) / 2
        theta = self.rng.multivariate_normal(self.theta, cov, method="cholesky")
        return self.phi(ctx.z) @ theta

    def act(self, ctx: Context) -> tuple[int, None]:
        # Propensity has no closed form for TS; estimated by Monte Carlo when
        # needed for logging (see propensity()).
        action, _ = self._argmax(self.sample_scores(ctx), ctx.mask)
        return action, None

    def propensity(self, ctx: Context, action: int, n_samples: int = 200) -> float:
        hits = sum(self._argmax(self.sample_scores(ctx), ctx.mask)[0] == action for _ in range(n_samples))
        return hits / n_samples
