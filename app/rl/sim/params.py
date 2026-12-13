"""Simulator parameters (docs/rl_spec.md §3). Defaults are plausible
placeholders; `app.rl.calibrate` overwrites the *fitted* ones from YouTube
data and saves them to JSON. All effects are on the log scale.

Reach and engagement-rate are modelled separately so that the primary reward
(engagement / followers = reach-per-follower × rate) and the secondary metric
(engagement / reach = rate) can disagree — e.g. a night slot can have low
reach but a loyal, high-rate audience."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from app.rl.actions import N_BLOCKS, N_DAYS, N_FORMATS, N_SLOTS


def _slot_table(block: list[float], weekend: float) -> list[float]:
    table = np.zeros((N_DAYS, N_BLOCKS))
    table[:] = block
    table[5:] += weekend
    return table.ravel().round(4).tolist()


@dataclass
class SimParams:
    source: str = "default"  # "default" | "calibrated:<date>"

    # Account population -----------------------------------------------
    log10_followers_min: float = 3.0     # 1k
    log10_followers_max: float = 5.7     # 500k
    reach_base_mu: float = float(np.log(0.10))   # views at 48h per follower (median)
    reach_base_sd: float = 0.8
    rate_base_mu: float = float(np.log(0.04))    # (likes+comments) per view (median)
    rate_base_sd: float = 0.5

    # Global effects (fitted) --------------------------------------------
    # 28 values, slot = day * 4 + block (night, morning, afternoon, evening)
    reach_slot: list[float] = field(
        default_factory=lambda: _slot_table([-0.5, -0.1, 0.1, 0.2], weekend=0.05)
    )
    rate_slot: list[float] = field(
        default_factory=lambda: _slot_table([0.1, 0.0, 0.0, 0.0], weekend=0.0)
    )
    reach_format: list[float] = field(default_factory=lambda: [0.0, 0.5])   # long, short
    rate_format: list[float] = field(default_factory=lambda: [0.0, -0.6])

    # Post features (fitted, standardized inputs z_title, z_tags) ----------
    rate_tags: float = 0.03
    rate_title: float = 0.0
    reach_short_tags: float = 0.05

    # How different accounts are (fitted: per-account deviation sd) ---------
    sd_reach_slot: float = 0.15
    sd_rate_slot: float = 0.10
    sd_reach_format: float = 0.40
    sd_rate_format: float = 0.30
    sd_slot_format: float = 0.05

    # Noise (fitted: residual sd on the log scale) ----------------------------
    sigma_reach: float = 0.5
    sigma_rate: float = 0.3

    # Behaviour of the simulated creator's own habit (set) ---------------------
    habit_skill: float = 1.0       # 0 = habit unrelated to what works, higher = better informed
    habit_sharpness: float = 2.0   # higher = habit concentrated on fewer actions

    def __post_init__(self) -> None:
        assert len(self.reach_slot) == N_SLOTS and len(self.rate_slot) == N_SLOTS
        assert len(self.reach_format) == N_FORMATS and len(self.rate_format) == N_FORMATS

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "SimParams":
        return cls(**json.loads(Path(path).read_text()))


DEFAULT_PARAMS_PATH = Path("data/rl/sim_params.json")


def load_params(path: str | Path | None = None) -> SimParams:
    """Calibrated params if they exist, else defaults."""
    path = Path(path) if path else DEFAULT_PARAMS_PATH
    return SimParams.load(path) if path.exists() else SimParams()
