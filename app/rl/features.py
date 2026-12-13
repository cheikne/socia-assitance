"""Feature maps φ(z, a) for the linear bandits. Each returns a matrix of shape
(N_ACTIONS, d): one feature row per action for the current post context z.

- additive: day + block + format (+ format×block) — few parameters, assumes
  the week pattern is "day effect + time-of-day effect"
- cell:     one weight per (day, block) slot + format (+ format×block) — the
  main setting, matches the simulator's slot table
- tabular:  one weight per action — the most flexible, slowest to learn
"""

from collections.abc import Callable

import numpy as np

from app.rl.actions import (
    ACTION_BLOCK,
    ACTION_DAY,
    ACTION_FORMAT,
    ACTION_SLOT,
    N_ACTIONS,
    N_BLOCKS,
    N_DAYS,
    N_SLOTS,
)

FeatureMap = Callable[[np.ndarray], np.ndarray]


def _onehot(index: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((len(index), n))
    out[np.arange(len(index)), index] = 1.0
    return out


_IS_SHORT = (ACTION_FORMAT == 1).astype(float)[:, None]
_DAY = _onehot(ACTION_DAY, N_DAYS)
_BLOCK = _onehot(ACTION_BLOCK, N_BLOCKS)
_SLOT = _onehot(ACTION_SLOT, N_SLOTS)
_ACTION = np.eye(N_ACTIONS)
_BIAS = np.ones((N_ACTIONS, 1))


def _context_part(z: np.ndarray) -> np.ndarray:
    z_title, z_tags = z
    return np.hstack([
        np.full((N_ACTIONS, 1), z_title),
        np.full((N_ACTIONS, 1), z_tags),
        _IS_SHORT * z_tags,
    ])


def additive(z: np.ndarray) -> np.ndarray:
    return np.hstack([_BIAS, _DAY, _BLOCK, _IS_SHORT, _IS_SHORT * _BLOCK, _context_part(z)])


def cell(z: np.ndarray) -> np.ndarray:
    return np.hstack([_BIAS, _SLOT, _IS_SHORT, _IS_SHORT * _BLOCK, _context_part(z)])


def tabular(z: np.ndarray) -> np.ndarray:
    return np.hstack([_ACTION, _context_part(z)])


FEATURE_MAPS: dict[str, FeatureMap] = {"additive": additive, "cell": cell, "tabular": tabular}
