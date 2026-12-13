import time

PREFIX = "[voice-timing]"


class TurnTimer:
    """Diagnostic-only latency tracker for one voice turn (T2 through T6).
    Marks are timestamped relative to when the timer is created (T2, the
    moment Silero detects speech has started)."""

    def __init__(self, label: str = "turn") -> None:
        self.label = label
        self._start = time.monotonic()
        self._marks: dict[str, float] = {}

    def mark(self, name: str, **extra: object) -> float:
        elapsed_ms = (time.monotonic() - self._start) * 1000
        self._marks[name] = elapsed_ms
        extras = " ".join(f"{key}={value}" for key, value in extra.items())
        print(f"{PREFIX} {self.label} {name} at {elapsed_ms:.0f}ms {extras}".rstrip())
        return elapsed_ms

    def summary(self) -> None:
        parts = " -> ".join(f"{name}={ms:.0f}ms" for name, ms in self._marks.items())
        print(f"{PREFIX} {self.label} summary: {parts}")
