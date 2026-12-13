"""Contextual-bandit simulator (docs/rl_spec.md §3): one simulated account,
one decision per post. No posting-history effect here — fatigue belongs to
the sequential (MDP) environment.

Generative model for account i, action a = (slot s, format f), post features z:

    log reach_rate(a) = ρ0_i + TR_i(t)[s] + FR_i[f] + β_reach · z
    log eng_rate(a)   = q0_i + TQ_i(t)[s] + FQ_i[f] + SF_i[s, f] + β_rate · z
    views      ~ Poisson(followers · reach_rate · LN(σ_reach))
    engagement ~ Poisson(views · eng_rate · LN(σ_rate))
    reward     = engagement / followers                       (primary)
    rate       = engagement / views                           (secondary)

LN(σ) is a mean-one lognormal factor, so E[reward] = reach_rate · eng_rate.
TR_i(t), TQ_i(t) blend two preference tables A → B to model audience drift.

Randomness is split into independent streams (account, contexts, noise) so
that every agent run on the same seed faces the same account, the same
sequence of posts and the same noise — common random numbers make agent
comparisons much less noisy.
"""

from dataclasses import dataclass

import numpy as np

from app.rl.actions import (
    ACTION_FORMAT,
    ACTION_SLOT,
    N_ACTIONS,
    N_FORMATS,
    N_SLOTS,
    format_mask,
)
from app.rl.sim.params import SimParams

N_CONTEXT = 2  # z = (title length, n hashtags), standardized
DRIFTS = ("none", "slow", "abrupt")


@dataclass
class Context:
    t: int                      # learning step (negative = pre-history)
    z: np.ndarray               # post features, shape (N_CONTEXT,)
    mask: np.ndarray            # allowed actions, shape (N_ACTIONS,)


@dataclass
class Outcome:
    reward: float               # engagement / followers
    views: int
    engagement: int
    expected: float             # E[reward | chosen action]
    oracle: float               # max_a E[reward | a] among allowed actions
    oracle_action: int
    expected_views: float       # E[views | chosen action]
    oracle_views: float         # E[views | oracle action]
    expected_rate: float        # E[engagement / views | chosen action] (secondary metric)


def _mean_one_lognormal(rng: np.random.Generator, sigma: float, size) -> np.ndarray:
    return np.exp(sigma * rng.standard_normal(size) - sigma**2 / 2)


class BanditSim:
    def __init__(
        self,
        params: SimParams,
        seed: int,
        horizon: int,
        n_history: int = 20,
        drift: str = "none",
        drift_start: int | None = None,
        drift_end: int | None = None,
        fixed_format: int | None = None,
    ):
        assert drift in DRIFTS
        self.p = params
        self.seed = seed
        self.horizon = horizon
        self.n_history = n_history
        self.drift = drift
        self.drift_start = horizon // 2 if drift_start is None else drift_start
        self.drift_end = (
            self.drift_start + horizon // 2 if drift_end is None else drift_end
        )
        self.mask = format_mask(fixed_format)
        self._sample_account(np.random.default_rng([seed, 0]))
        total = n_history + horizon
        ctx_rng = np.random.default_rng([seed, 1])
        self._z = ctx_rng.standard_normal((total, N_CONTEXT))
        noise_rng = np.random.default_rng([seed, 2])
        self._noise_reach = noise_rng.standard_normal(total)
        self._noise_rate = noise_rng.standard_normal(total)

    # ---- account ------------------------------------------------------

    def _sample_account(self, rng: np.random.Generator) -> None:
        p = self.p
        self.followers = int(10 ** rng.uniform(p.log10_followers_min, p.log10_followers_max))
        self.reach0 = rng.normal(p.reach_base_mu, p.reach_base_sd)
        self.rate0 = rng.normal(p.rate_base_mu, p.rate_base_sd)
        reach_slot, rate_slot = np.array(p.reach_slot), np.array(p.rate_slot)

        def table(global_effect, sd):
            return global_effect + rng.normal(0, sd, N_SLOTS)

        # A = before drift, B = after drift (both deviate from the global table).
        self.TR = [table(reach_slot, p.sd_reach_slot), table(reach_slot, p.sd_reach_slot)]
        self.TQ = [table(rate_slot, p.sd_rate_slot), table(rate_slot, p.sd_rate_slot)]
        if self.drift != "none":
            # Make the change meaningful: B also shifts the daily pattern by one
            # block (audience moves later/earlier), on top of fresh deviations.
            shift = rng.choice([-1, 1])
            for tables in (self.TR, self.TQ):
                b = tables[1].reshape(7, 4)
                tables[1] = np.roll(b, shift, axis=1).ravel()
        self.FR = np.array(p.reach_format) + rng.normal(0, p.sd_reach_format, N_FORMATS)
        self.FQ = np.array(p.rate_format) + rng.normal(0, p.sd_rate_format, N_FORMATS)
        self.SF = rng.normal(0, p.sd_slot_format, (N_SLOTS, N_FORMATS))
        self._habit_noise = rng.standard_normal(N_ACTIONS)

    def _drift_weight(self, t: int) -> float:
        if self.drift == "none" or t < self.drift_start:
            return 0.0
        if self.drift == "abrupt":
            return 1.0
        return min(1.0, (t - self.drift_start) / max(1, self.drift_end - self.drift_start))

    # ---- expected values ------------------------------------------------

    def log_rates(self, t: int, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(log reach rate, log engagement rate) for every action, shape (N_ACTIONS,)."""
        p, w = self.p, self._drift_weight(t)
        tr = (1 - w) * self.TR[0] + w * self.TR[1]
        tq = (1 - w) * self.TQ[0] + w * self.TQ[1]
        is_short = ACTION_FORMAT == 1
        z_title, z_tags = z
        log_reach = (
            self.reach0 + tr[ACTION_SLOT] + self.FR[ACTION_FORMAT]
            + p.reach_short_tags * z_tags * is_short
        )
        log_rate = (
            self.rate0 + tq[ACTION_SLOT] + self.FQ[ACTION_FORMAT]
            + self.SF[ACTION_SLOT, ACTION_FORMAT]
            + p.rate_tags * z_tags + p.rate_title * z_title
        )
        return log_reach, log_rate

    def expected_rewards(self, t: int, z: np.ndarray) -> np.ndarray:
        log_reach, log_rate = self.log_rates(t, z)
        return np.exp(log_reach + log_rate)

    # ---- interaction ------------------------------------------------------

    def context(self, t: int) -> Context:
        return Context(t=t, z=self._z[t + self.n_history], mask=self.mask)

    def step(self, t: int, action: int, rate_multiplier: float = 1.0) -> Outcome:
        """`rate_multiplier` scales the engagement rate of this post — used by
        the sequential environment to apply posting fatigue (1.0 = none)."""
        assert self.mask[action], "action not allowed in this context"
        i = t + self.n_history
        z = self._z[i]
        log_reach, log_rate = self.log_rates(t, z)
        mu = np.exp(log_reach + log_rate)
        allowed = np.where(self.mask, mu, -np.inf)
        best = int(np.argmax(allowed))
        rng = np.random.default_rng([self.seed, 3, i])  # same draw for every agent at step i
        lam_views = self.followers * np.exp(
            log_reach[action] + self.p.sigma_reach * self._noise_reach[i] - self.p.sigma_reach**2 / 2
        )
        views = int(rng.poisson(lam_views))
        rate = rate_multiplier * np.exp(
            log_rate[action] + self.p.sigma_rate * self._noise_rate[i] - self.p.sigma_rate**2 / 2)
        engagement = int(rng.poisson(views * min(rate, 1.0)))
        return Outcome(
            reward=engagement / self.followers,
            views=views,
            engagement=engagement,
            expected=float(mu[action] * rate_multiplier),
            oracle=float(mu[best]),
            oracle_action=best,
            expected_views=float(self.followers * np.exp(log_reach[action])),
            oracle_views=float(self.followers * np.exp(log_reach[best])),
            expected_rate=float(rate_multiplier * np.exp(log_rate[action])),
        )

    # ---- the creator's own habit (baseline c + pre-history) ---------------

    def habit_probs(self) -> np.ndarray:
        """The creator's usual posting distribution: partly informed by what
        works for them (habit_skill), partly idiosyncratic."""
        log_mu = np.log(self.expected_rewards(0, np.zeros(N_CONTEXT)))
        standardized = (log_mu - log_mu.mean()) / (log_mu.std() + 1e-9)
        logits = self.p.habit_sharpness * (self.p.habit_skill * standardized + self._habit_noise)
        logits = np.where(self.mask, logits, -np.inf)
        probs = np.exp(logits - logits.max())
        return probs / probs.sum()

    def history(self) -> list[tuple[Context, int, Outcome]]:
        """n_history past posts made under the creator's habit — what an
        account brings when it starts using the assistant."""
        rng = np.random.default_rng([self.seed, 4])
        probs = self.habit_probs()
        out = []
        for t in range(-self.n_history, 0):
            action = int(rng.choice(N_ACTIONS, p=probs))
            out.append((self.context(t), action, self.step(t, action)))
        return out

    def habit_reference(self) -> float:
        """True expected reward of the habit policy (metrics normalization only
        — agents never see it)."""
        return float(self.habit_probs() @ self.expected_rewards(0, np.zeros(N_CONTEXT)))

    def habit_reference_views(self) -> float:
        log_reach, _ = self.log_rates(0, np.zeros(N_CONTEXT))
        return float(self.habit_probs() @ (self.followers * np.exp(log_reach)))
