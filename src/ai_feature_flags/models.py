"""Typed contracts.

The central difference from an ordinary feature flag: a traditional flag is on or off
and a bug is a crash. An AI feature is neither — it degrades. So a flag here carries a
quality definition, a rollout schedule, and the evidence bar each transition must
clear, rather than just a percentage.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

FlagState = Literal["off", "rolling_out", "paused", "live", "rolled_back", "shadow"]
Segment = Literal["internal", "beta", "general"]

# Order matters: a rollout reaches internal users before beta before everyone.
SEGMENT_ORDER: dict[str, int] = {"internal": 0, "beta": 1, "general": 2}


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Stage(BaseModel):
    """One step of a rollout schedule."""

    percentage: float
    min_hours: float = 2.0
    segment: Segment = "general"

    @field_validator("percentage")
    @classmethod
    def _pct(cls, v: float) -> float:
        if not 0 <= v <= 100:
            raise ValueError("percentage must be between 0 and 100")
        return v


DEFAULT_SCHEDULE = [
    Stage(percentage=1, min_hours=2, segment="internal"),
    Stage(percentage=5, min_hours=6, segment="beta"),
    Stage(percentage=25, min_hours=24),
    Stage(percentage=50, min_hours=24),
    Stage(percentage=100, min_hours=0),
]


class Targeting(BaseModel):
    """Who is eligible before the percentage is even applied.

    Allow and block lists are absolute and evaluated first: an operator who has pinned
    a specific account into or out of a rollout has made a decision the sampler must
    not overrule.
    """

    segments: list[Segment] = Field(default_factory=lambda: ["internal", "beta", "general"])
    allowlist: list[str] = Field(default_factory=list)
    blocklist: list[str] = Field(default_factory=list)
    countries: list[str] = Field(default_factory=list)   # empty means everywhere
    metadata_equals: dict[str, str] = Field(default_factory=dict)


class QualityConfig(BaseModel):
    """What "worse" means for this flag, in numbers, decided before the rollout.

    `margin` is the non-inferiority margin — how much degradation is tolerable in
    exchange for whatever the variant buys. It is a product decision. A team that
    cannot state it has not decided whether they want the feature.
    """

    metric: str = "quality"
    margin: float = 0.03
    absolute_floor: float | None = None
    advance_alpha: float = 0.05
    rollback_alpha: float = 0.20
    min_n_per_arm: int = 100
    window_size: int = 500          # rolling evaluations kept per arm
    cooldown_hours: float = 6.0     # after a rollback, before any re-advance
    # Consecutive checks that must all say "rollback" before one fires.
    # The gate is evaluated continuously, so a per-check false-positive rate
    # compounds across the life of a rollout: at 7% per check over a dozen checks,
    # falsely rolling back a healthy variant goes from unlikely to near-certain.
    # Requiring the breach to persist turns that rate into roughly its own power.
    sustained_breaches: int = 3
    # Advancing needs sustained evidence too. Without this the asymmetry ran the WRONG
    # way: rollback required N consecutive breaches while advance returned on a single
    # check, so an identical variant advanced at least once across twelve checks 98.8%
    # of the time. It was harder to protect users than to expose them.
    sustained_advances: int = 2


class Flag(BaseModel):
    name: str
    description: str = ""
    state: FlagState = "off"
    stage_index: int = 0
    schedule: list[Stage] = Field(default_factory=lambda: list(DEFAULT_SCHEDULE))
    targeting: Targeting = Field(default_factory=Targeting)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    rollback_count: int = 0
    consecutive_breaches: int = 0   # resets on any non-rollback verdict
    consecutive_advances: int = 0   # resets on any non-advance verdict
    burned: bool = False            # rolled back twice — needs a human, not a retry
    created_at: datetime = Field(default_factory=_now)
    stage_entered_at: datetime | None = None
    last_rollback_at: datetime | None = None

    @property
    def percentage(self) -> float:
        if self.state in ("off", "rolled_back"):
            return 0.0
        if self.state == "live":
            return 100.0
        if self.state == "shadow":
            return 0.0   # shadow runs the variant but shows nobody the result
        if not self.schedule:
            return 0.0
        return self.schedule[min(self.stage_index, len(self.schedule) - 1)].percentage

    @property
    def current_stage(self) -> Stage | None:
        if not self.schedule or self.stage_index >= len(self.schedule):
            return None
        return self.schedule[self.stage_index]

    @property
    def is_final_stage(self) -> bool:
        return self.stage_index >= len(self.schedule) - 1


class EvaluationContext(BaseModel):
    """What the calling application knows about this request."""

    unit_id: str
    segment: Segment = "general"
    country: str = ""
    metadata: dict[str, str] = Field(default_factory=dict)


class Assignment(BaseModel):
    variant: Literal["baseline", "experimental"]
    reason: str
    shadow: bool = False    # experimental was computed but baseline was shown

    @property
    def show_experimental(self) -> bool:
        return self.variant == "experimental" and not self.shadow


class QualityEvent(BaseModel):
    """One scored response. Written asynchronously, off the request path."""

    id: str
    flag_name: str
    unit_id: str
    variant: str
    at: datetime = Field(default_factory=_now)
    score: float = 0.0          # 1 for a pass, 0 for a fail, or a 1-5 judge rating
    passed: bool = True
    latency_ms: float = 0.0
    errored: bool = False
    shadow: bool = False
    # Which quality dimension this event scores. A flag gates on ONE metric; events
    # for another must not be counted, or `QualityConfig.metric` is decorative.
    metric: str = "quality"
    note: str = ""


class RolloutEvent(BaseModel):
    at: datetime = Field(default_factory=_now)
    flag_name: str
    action: str
    from_stage: int
    to_stage: int
    actor: str = "auto"
    reason: str = ""
