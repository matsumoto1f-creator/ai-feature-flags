"""Simulation harness.

Drives a rollout through the real SDK, the real quality tracker and the real gate,
against variants with a KNOWN true quality. That is what makes the demo checkable:
you can ask whether the rollout advanced a variant that was genuinely fine, and held
one that was not.

Time is injected rather than slept. A staged rollout has hour-scale minimums, and a
demo that waited for them would not be a demo.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from ai_feature_flags import rollout
from ai_feature_flags.evaluate import FlagClient
from ai_feature_flags.models import EvaluationContext, Flag, QualityEvent
from ai_feature_flags.quality import QualityTracker


def _draw(*parts: str) -> float:
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


@dataclass
class Tick:
    at: datetime
    stage: int
    percentage: float
    action: str
    reason: str


@dataclass
class SimResult:
    ticks: list[Tick] = field(default_factory=list)
    final_state: str = ""
    rollbacks: int = 0
    burned: bool = False
    served: int = 0


def run(
    flag: Flag,
    tracker: QualityTracker,
    baseline_quality: float,
    variant_quality: float,
    *,
    requests_per_tick: int = 400,
    ticks: int = 30,
    hours_per_tick: float = 3.0,
    start: datetime | None = None,
    segment: str = "internal",
    variant_quality_after: float | None = None,
    degrade_at_tick: int | None = None,
) -> SimResult:
    """Serve traffic and tick the rollout.

    `degrade_at_tick` lets a variant that looked fine early turn bad later — the
    scenario staged rollouts exist for, and the one a single up-front check misses.
    """
    now = start or datetime(2026, 8, 26, 9, 0, tzinfo=timezone.utc)
    # Anchor the flag's clock to the simulated one, or stage dwell times are measured
    # against wall-clock now and read as negative.
    if flag.stage_entered_at is None or flag.stage_entered_at > now:
        flag.stage_entered_at = now
    client = FlagClient(resolve=lambda name: flag, ttl_seconds=0.0)
    result = SimResult()
    unit = 0

    for tick in range(ticks):
        quality = variant_quality
        if degrade_at_tick is not None and tick >= degrade_at_tick and variant_quality_after is not None:
            quality = variant_quality_after

        for _ in range(requests_per_tick):
            unit += 1
            unit_id = f"u{unit}"
            # Segment mix: the early stages target internal users, so the simulation
            # has to contain some or those stages never accumulate observations.
            ctx_segment = segment if _draw("seg", unit_id) < 0.35 else "general"
            assignment = client.evaluate(
                flag.name, EvaluationContext(unit_id=unit_id, segment=ctx_segment)
            )
            variant = "experimental" if assignment.variant == "experimental" else "baseline"
            rate = quality if variant == "experimental" else baseline_quality
            passed = _draw("q", variant, unit_id) < rate

            tracker.record(QualityEvent(
                id=uuid.uuid4().hex[:12], flag_name=flag.name, unit_id=unit_id,
                variant=variant, at=now, score=1.0 if passed else 0.0, passed=passed,
                shadow=assignment.shadow,
            ))
            result.served += 1

        decision = rollout.check(flag, tracker, now=now)
        flag = rollout.apply(decision, tracker, now=now)
        result.ticks.append(Tick(now, flag.stage_index, flag.percentage,
                                 decision.action, decision.reason))
        if decision.action == "rollback":
            result.rollbacks += 1
        if flag.state in ("live", "off") or flag.burned:
            break
        now += timedelta(hours=hours_per_tick)

    result.final_state = flag.state
    result.burned = flag.burned
    return result
