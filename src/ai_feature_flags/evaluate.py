"""The client SDK — the only part of this system an application team touches.

Three properties, in the order they matter:

**It fails to baseline, always.** Every failure path — service unreachable, flag
missing, malformed config, an exception in the targeting rules — returns the baseline
variant. A flag service that can take down the feature it gates is worse than no flag
service, and this is the single most important line of code in the package.

**Assignment is a pure function of (flag name, unit id).** Same user, same variant,
every time, across restarts and across processes. The bucketing comes from
`prompt_experiments.assign`, the same splitter the A/B platform uses — one
implementation, tested in one place.

**Config is cached with a TTL.** Evaluation happens on the request path and must not
add a network round trip. Stale-by-seconds is fine; a flag change reaching a caller a
few seconds late has never hurt anyone. Stale-forever is not, hence the TTL.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from prompt_experiments.assign import BUCKETS, bucket

from ai_feature_flags.models import Assignment, EvaluationContext, Flag
from ai_feature_flags.targeting import bypasses_sampler, eligible

CACHE_TTL_SECONDS = 10.0


@dataclass
class _CacheEntry:
    flag: Flag
    fetched_at: float


@dataclass
class FlagClient:
    """Drop-in client. Three lines to integrate:

        client = FlagClient(resolve=store.get_flag)
        assignment = client.evaluate("new-summariser", EvaluationContext(unit_id=user.id))
        text = new_summary(...) if assignment.show_experimental else old_summary(...)
    """

    resolve: Callable[[str], Flag | None]
    ttl_seconds: float = CACHE_TTL_SECONDS
    _cache: dict[str, _CacheEntry] = field(default_factory=dict, repr=False)
    _clock: Callable[[], float] = field(default=time.monotonic, repr=False)

    def _fetch(self, name: str) -> Flag | None:
        entry = self._cache.get(name)
        now = self._clock()
        if entry and now - entry.fetched_at < self.ttl_seconds:
            return entry.flag
        try:
            flag = self.resolve(name)
        except Exception:  # noqa: BLE001 - deliberately broad; see the module docstring
            # Serve the last known config if there is one; the alternative is
            # flipping every user's experience because a lookup timed out.
            return entry.flag if entry else None
        if flag is not None:
            self._cache[name] = _CacheEntry(flag, now)
        return flag

    def evaluate(self, name: str, context: EvaluationContext) -> Assignment:
        try:
            return self._evaluate(name, context)
        except Exception as exc:  # noqa: BLE001
            return Assignment(variant="baseline", reason=f"evaluation failed, fell back: {exc}")

    def _evaluate(self, name: str, context: EvaluationContext) -> Assignment:
        flag = self._fetch(name)
        if flag is None:
            return Assignment(variant="baseline", reason=f"no flag {name!r} — baseline")

        if flag.state in ("off", "rolled_back"):
            return Assignment(variant="baseline", reason=f"flag is {flag.state}")

        if flag.state == "shadow":
            # The variant runs; the user still sees baseline. The caller is expected
            # to compute both and show the first.
            return Assignment(variant="experimental", reason="shadow mode — result is logged, not shown",
                              shadow=True)

        allowed, why = eligible(flag.targeting, context, flag.current_stage)
        if not allowed:
            return Assignment(variant="baseline", reason=why)

        if bypasses_sampler(flag.targeting, context):
            return Assignment(variant="experimental", reason=why)

        if flag.state == "live":
            return Assignment(variant="experimental", reason="flag is fully rolled out")

        share = flag.percentage / 100.0
        if share <= 0:
            return Assignment(variant="baseline", reason="stage percentage is 0")
        if bucket(name, context.unit_id) < share * BUCKETS:
            return Assignment(variant="experimental",
                              reason=f"in the {flag.percentage:g}% rollout at stage {flag.stage_index + 1}")
        return Assignment(variant="baseline",
                          reason=f"outside the {flag.percentage:g}% rollout")
