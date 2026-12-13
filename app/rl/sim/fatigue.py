"""Posting-fatigue family (docs/rl_spec.md §4): a multiplier in [0, 1] on the
engagement rate of a new post, given how long ago the previous posts were.

    exp:     max(0, 1 − α · Σ_k exp(−Δt_k / τ))
    window:  1 − α · 1[ #posts in the last τ hours ≥ n ]
    satur:   1 / (1 + α · Σ_k exp(−Δt_k / τ))

α = strength (0 = no fatigue, the control), τ = memory in hours. The forms
differ in shape: exp is additive and can wipe a post out, window is a hard
"too soon" rule, satur has diminishing penalties for each extra post.
"""

from dataclasses import dataclass

import numpy as np

FORMS = ("exp", "window", "satur")


@dataclass(frozen=True)
class Fatigue:
    form: str = "exp"
    alpha: float = 0.0
    tau_h: float = 48.0
    n: int = 1  # window form only

    def __post_init__(self) -> None:
        assert self.form in FORMS

    def factor(self, hours_since_posts: np.ndarray) -> float:
        if self.alpha == 0 or len(hours_since_posts) == 0:
            return 1.0
        dt = np.asarray(hours_since_posts, dtype=float)
        if self.form == "window":
            return 1.0 - self.alpha * float((dt < self.tau_h).sum() >= self.n)
        load = float(np.exp(-dt / self.tau_h).sum())
        if self.form == "exp":
            return max(0.0, 1.0 - self.alpha * load)
        return 1.0 / (1.0 + self.alpha * load)

    @property
    def label(self) -> str:
        return f"{self.form} α={self.alpha:g} τ={self.tau_h:g}h"
