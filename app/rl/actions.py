"""Action space: (slot, format). The week is 7 days × 4 blocks of local time
= 28 slots; formats are platform-specific (YouTube: long | short).
Action index a = slot * N_FORMATS + format."""

import numpy as np

DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
BLOCK_NAMES = ("night", "morning", "afternoon", "evening")
BLOCK_HOURS = ((0, 6), (6, 12), (12, 18), (18, 24))
FORMATS = ("long", "short")

N_DAYS = len(DAY_NAMES)
N_BLOCKS = len(BLOCK_NAMES)
N_SLOTS = N_DAYS * N_BLOCKS
N_FORMATS = len(FORMATS)
N_ACTIONS = N_SLOTS * N_FORMATS

# Lookup arrays indexed by action.
ACTION_SLOT = np.repeat(np.arange(N_SLOTS), N_FORMATS)
ACTION_FORMAT = np.tile(np.arange(N_FORMATS), N_SLOTS)
ACTION_DAY = ACTION_SLOT // N_BLOCKS
ACTION_BLOCK = ACTION_SLOT % N_BLOCKS


def slot_of(day: int, block: int) -> int:
    return day * N_BLOCKS + block


def block_of_hour(hour: int) -> int:
    return hour // 6


def encode(slot: int, fmt: int) -> int:
    return slot * N_FORMATS + fmt


def label(action: int) -> str:
    return (
        f"{DAY_NAMES[ACTION_DAY[action]]} {BLOCK_NAMES[ACTION_BLOCK[action]]}"
        f" · {FORMATS[ACTION_FORMAT[action]]}"
    )


def format_mask(fixed_format: int | None) -> np.ndarray:
    """Allowed actions: all, or only those with the given format (the app
    case where the user already has the content)."""
    if fixed_format is None:
        return np.ones(N_ACTIONS, dtype=bool)
    return ACTION_FORMAT == fixed_format
