"""Quality measurement.

Two rules that shape everything here.

**Scoring never touches the request path.** The user gets their response; the score is
computed afterwards. An AI feature that got slower because it was being watched would
be a monitoring system that causes the degradation it detects.

**Windows are bounded and recent.** A rollout decision made against all history is a
decision dominated by data from a configuration that no longer exists. The comparison
is always variant-now against baseline-now, over the same window, so a shift in
traffic mix moves both arms together instead of masquerading as a quality change.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from statistics import mean, pstdev

from ai_feature_flags.models import QualityEvent


@dataclass
class WindowStats:
    n: int = 0
    passes: int = 0
    mean: float = 0.0
    stdev: float = 0.0
    p10: float = 0.0
    errors: int = 0

    @property
    def pass_rate(self) -> float:
        return self.passes / self.n if self.n else 0.0

    @property
    def error_rate(self) -> float:
        return self.errors / self.n if self.n else 0.0


@dataclass
class QualityWindow:
    """A bounded rolling window of scored responses for one arm."""

    size: int = 500
    events: deque[QualityEvent] = field(default_factory=deque)

    def ensure_size(self, size: int) -> None:
        """Grow the window if a caller needs more history than it was built with.

        Only ever grows. A read-site limit can narrow a window but cannot widen one —
        events already dropped are gone — so the capacity has to be raised at the
        WRITE side, before the data is discarded. Getting this backwards is why a flag
        asking for 2199 observations silently received 500.
        """
        self.size = max(self.size, size)

    def add(self, event: QualityEvent) -> None:
        self.events.append(event)
        while len(self.events) > self.size:
            self.events.popleft()

    def recent(self, hours: float | None = None, now: datetime | None = None,
               limit: int | None = None, metric: str | None = None) -> list[QualityEvent]:
        events = list(self.events)
        if metric is not None:
            events = [e for e in events if e.metric == metric]
        if hours is not None:
            cutoff = (now or datetime.now(timezone.utc)) - timedelta(hours=hours)
            events = [e for e in events if e.at >= cutoff]
        # The caller's window wins. A flag that configures window_size must get that
        # window even when the tracker it was handed was built with a different one —
        # otherwise the setting is decorative, which it was.
        return events[-limit:] if limit is not None else events

    def stats(self, hours: float | None = None, now: datetime | None = None,
              limit: int | None = None, metric: str | None = None) -> WindowStats:
        events = self.recent(hours, now, limit, metric)
        if not events:
            return WindowStats()

        scored = [e for e in events if not e.errored]
        scores = [e.score for e in scored]
        ordered = sorted(scores)

        return WindowStats(
            n=len(events),
            passes=sum(1 for e in scored if e.passed),
            mean=mean(scores) if scores else 0.0,
            stdev=pstdev(scores) if len(scores) > 1 else 0.0,
            # P10 rather than the mean alone: a feature that is excellent for most
            # users and broken for a tenth of them has a healthy average and an
            # unacceptable tail, and the tail is what generates support tickets.
            p10=ordered[max(0, int(0.10 * len(ordered)) - 1)] if ordered else 0.0,
            errors=sum(1 for e in events if e.errored),
        )


class QualityTracker:
    """Windows per (flag, variant), fed asynchronously."""

    def __init__(self, size: int = 500) -> None:
        self._size = size
        self._windows: dict[tuple[str, str], QualityWindow] = {}

    def record(self, event: QualityEvent) -> None:
        key = (event.flag_name, event.variant)
        self._windows.setdefault(key, QualityWindow(self._size)).add(event)

    def window(self, flag_name: str, variant: str) -> QualityWindow:
        return self._windows.setdefault((flag_name, variant), QualityWindow(self._size))

    def stats(self, flag_name: str, variant: str, hours: float | None = None,
              now: datetime | None = None, limit: int | None = None,
              metric: str | None = None) -> WindowStats:
        return self.window(flag_name, variant).stats(hours, now, limit, metric)

    def ensure_size(self, size: int) -> None:
        self._size = max(self._size, size)
        for window in self._windows.values():
            window.ensure_size(size)


def default_scorer(text: str) -> tuple[float, bool]:
    """Placeholder scorer for the offline path: pass/fail on a sentinel.

    Real deployments plug in an LLM-as-judge or a task-specific check here. Kept
    trivial on purpose — a fixture that pretends to be a judge invites its numbers
    being quoted as though they meant something.
    """
    passed = text.strip().upper().startswith("PASS")
    return (1.0 if passed else 0.0), passed
