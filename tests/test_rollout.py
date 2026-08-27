"""Rollout lifecycle, targeting and the SDK's failure behaviour."""

from datetime import datetime, timedelta, timezone

import pytest

from ai_feature_flags import rollout, simulate
from ai_feature_flags.evaluate import FlagClient
from ai_feature_flags.feasibility import assess
from ai_feature_flags.models import (
    EvaluationContext,
    Flag,
    QualityConfig,
    QualityEvent,
    Stage,
    Targeting,
)
from ai_feature_flags.quality import QualityTracker

T0 = datetime(2026, 8, 26, 9, 0, tzinfo=timezone.utc)
SCHEDULE = [
    Stage(percentage=10, min_hours=2, segment="internal"),
    Stage(percentage=25, min_hours=6, segment="beta"),
    Stage(percentage=50, min_hours=12),
    Stage(percentage=100, min_hours=0),
]


def make(**quality) -> Flag:
    defaults = {"margin": 0.03, "min_n_per_arm": 150}
    defaults.update(quality)
    flag = Flag(name="f", schedule=list(SCHEDULE), quality=QualityConfig(**defaults))
    return rollout.start(flag, now=T0)


# ---- the SDK ------------------------------------------------------------
def test_the_sdk_falls_back_to_baseline_when_lookup_raises():
    """The single most important behaviour in the package: a flag service that can
    take down the feature it gates is worse than no flag service."""
    def explode(_name: str) -> Flag:
        raise ConnectionError("flag service unreachable")

    client = FlagClient(resolve=explode)
    assignment = client.evaluate("f", EvaluationContext(unit_id="u1"))
    assert assignment.variant == "baseline"


def test_an_unknown_flag_serves_baseline():
    client = FlagClient(resolve=lambda _n: None)
    assert client.evaluate("nope", EvaluationContext(unit_id="u1")).variant == "baseline"


def test_a_cached_config_survives_a_later_outage():
    flag = make()
    calls = {"n": 0}

    def flaky(_name: str) -> Flag:
        calls["n"] += 1
        if calls["n"] > 1:
            raise ConnectionError("gone")
        return flag

    client = FlagClient(resolve=flaky, ttl_seconds=0.0)
    first = client.evaluate("f", EvaluationContext(unit_id="u1", segment="internal"))
    second = client.evaluate("f", EvaluationContext(unit_id="u1", segment="internal"))
    assert first.variant == second.variant  # served from cache, not flipped


def test_assignment_is_stable_for_a_unit():
    flag = make()
    client = FlagClient(resolve=lambda _n: flag, ttl_seconds=0.0)
    ctx = EvaluationContext(unit_id="u42", segment="internal")
    assert len({client.evaluate("f", ctx).variant for _ in range(50)}) == 1


# ---- targeting ----------------------------------------------------------
def test_the_allowlist_beats_the_sampler():
    """The support engineer who pinned a complaining customer in must not be
    overruled by a hash."""
    flag = make()
    flag.targeting = Targeting(allowlist=["vip"])
    client = FlagClient(resolve=lambda _n: flag, ttl_seconds=0.0)
    assert client.evaluate("f", EvaluationContext(unit_id="vip", segment="internal")).variant == "experimental"


def test_the_blocklist_beats_the_allowlist():
    flag = make()
    flag.targeting = Targeting(allowlist=["u1"], blocklist=["u1"])
    client = FlagClient(resolve=lambda _n: flag, ttl_seconds=0.0)
    assert client.evaluate("f", EvaluationContext(unit_id="u1")).variant == "baseline"


def test_an_internal_stage_does_not_leak_to_everyone():
    flag = make()   # stage 0 targets internal
    client = FlagClient(resolve=lambda _n: flag, ttl_seconds=0.0)
    general = [client.evaluate("f", EvaluationContext(unit_id=f"u{i}", segment="general"))
               for i in range(200)]
    assert all(a.variant == "baseline" for a in general)


def test_shadow_mode_computes_the_variant_but_shows_baseline():
    flag = make()
    flag.state = "shadow"
    client = FlagClient(resolve=lambda _n: flag, ttl_seconds=0.0)
    assignment = client.evaluate("f", EvaluationContext(unit_id="u1"))
    assert assignment.variant == "experimental"
    assert assignment.shadow is True
    assert assignment.show_experimental is False


# ---- the state machine --------------------------------------------------
def _fill(tracker: QualityTracker, flag_name: str, variant: str, n: int, rate: float, at=T0):
    for i in range(n):
        passed = (i % 100) < rate * 100
        tracker.record(QualityEvent(id=f"{variant}{i}", flag_name=flag_name, unit_id=f"u{i}",
                                    variant=variant, score=1.0 if passed else 0.0,
                                    passed=passed, at=at))


def test_a_single_bad_check_does_not_roll_back():
    """The gate runs continuously, so one check's false-positive rate compounds
    across a rollout. The breach has to persist."""
    flag = make(sustained_breaches=3)
    tracker = QualityTracker()
    _fill(tracker, "f", "baseline", 500, 0.80)
    _fill(tracker, "f", "experimental", 500, 0.65)

    decision = rollout.check(flag, tracker, now=T0 + timedelta(hours=3))
    assert decision.action == "breach"
    rollout.apply(decision, tracker)
    assert flag.consecutive_breaches == 1
    assert flag.state == "rolling_out"


def test_a_sustained_breach_rolls_back():
    flag = make(sustained_breaches=2)
    tracker = QualityTracker()
    _fill(tracker, "f", "baseline", 500, 0.80)
    _fill(tracker, "f", "experimental", 500, 0.65)

    for _ in range(2):
        decision = rollout.check(flag, tracker, now=T0 + timedelta(hours=3))
        rollout.apply(decision, tracker)
    assert flag.state == "rolled_back"


def test_a_recovering_check_clears_the_breach_streak():
    """Consecutive, not merely frequent."""
    flag = make(sustained_breaches=3)
    tracker = QualityTracker()
    _fill(tracker, "f", "baseline", 500, 0.80)
    _fill(tracker, "f", "experimental", 500, 0.65)
    rollout.apply(rollout.check(flag, tracker, now=T0 + timedelta(hours=3)), tracker)
    assert flag.consecutive_breaches == 1

    tracker.window("f", "experimental").events.clear()
    _fill(tracker, "f", "experimental", 500, 0.80)
    rollout.apply(rollout.check(flag, tracker, now=T0 + timedelta(hours=3)), tracker)
    assert flag.consecutive_breaches == 0


def test_rollback_clears_the_variant_window():
    """The flapping trap: the window describes a configuration that stopped serving,
    and must not be inherited by the next attempt."""
    flag = make(sustained_breaches=1)
    tracker = QualityTracker()
    _fill(tracker, "f", "baseline", 500, 0.80)
    _fill(tracker, "f", "experimental", 500, 0.60)

    rollout.apply(rollout.check(flag, tracker, now=T0 + timedelta(hours=3)), tracker)
    assert flag.state == "rolled_back"
    assert tracker.stats("f", "experimental").n == 0


def test_cooldown_blocks_an_immediate_retry():
    flag = make(sustained_breaches=1, cooldown_hours=6)
    tracker = QualityTracker()
    _fill(tracker, "f", "baseline", 500, 0.80)
    _fill(tracker, "f", "experimental", 500, 0.60)
    rollout.apply(rollout.check(flag, tracker, now=T0 + timedelta(hours=3)), tracker)

    decision = rollout.check(flag, tracker, now=T0 + timedelta(hours=4))
    assert decision.action == "hold" and "cooling down" in decision.reason

    later = rollout.check(flag, tracker, now=T0 + timedelta(hours=12))
    assert later.action == "retry"


def test_two_rollbacks_burn_the_flag():
    """Twice wrong is a signal for a person, not a third attempt."""
    flag = make(sustained_breaches=1, cooldown_hours=1)
    tracker = QualityTracker()
    for hour in (3, 6):
        _fill(tracker, "f", "baseline", 500, 0.80)
        _fill(tracker, "f", "experimental", 500, 0.60)
        rollout.apply(rollout.check(flag, tracker, now=T0 + timedelta(hours=hour)), tracker)
        if flag.state == "rolled_back" and hour == 3:
            rollout.apply(rollout.check(flag, tracker, now=T0 + timedelta(hours=5)), tracker)

    assert flag.rollback_count == 2
    assert flag.burned is True
    blocked = rollout.check(flag, tracker, now=T0 + timedelta(days=30))
    assert blocked.action == "blocked"

    with pytest.raises(ValueError, match="burned"):
        rollout.start(flag)


def test_stage_dwell_time_gates_separately_from_quality():
    # The FLAG's window is authoritative at the decision point, so it has to be
    # configured here too — handing in a big tracker is not enough, which is the
    # whole point of the window_size fix.
    flag = make(window_size=6000)
    tracker = QualityTracker(size=6000)
    _fill(tracker, "f", "baseline", 6000, 0.80)
    _fill(tracker, "f", "experimental", 6000, 0.80)

    early = rollout.check(flag, tracker, now=T0 + timedelta(minutes=30))
    assert early.action == "hold" and "minimum" in early.reason

    # Dwell time satisfied and quality equal: the gate now passes. It still holds
    # once, because advancing takes sustained evidence (see sustained_advances) —
    # but for a DIFFERENT reason than the early hold, which is the thing this test
    # is here to keep separate. If dwell and quality ever collapse into one gate,
    # this reason check goes red.
    mid = rollout.check(flag, tracker, now=T0 + timedelta(hours=3))
    assert mid.action == "hold"
    assert "minimum" not in mid.reason and "consecutive" in mid.reason
    rollout.apply(mid, tracker)

    later = rollout.check(flag, tracker, now=T0 + timedelta(hours=3))
    assert later.action == "advance"


def test_the_configured_window_size_is_actually_honoured():
    """The defect: QualityConfig.window_size was documented as 'rolling evaluations
    kept per arm' and never reached QualityTracker. Setting it to 10 retained 50 —
    the setting was decorative, which is a claim of capability the code did not have.
    """
    flag = make(window_size=10, min_n_per_arm=5)
    tracker = QualityTracker()                      # built with its own default of 500
    _fill(tracker, "f", "baseline", 100, 0.80)
    _fill(tracker, "f", "experimental", 100, 0.20)  # only the LAST 10 should be read

    decision = rollout.check(flag, tracker, now=T0 + timedelta(hours=3))
    assert decision.verdict is not None
    assert decision.verdict.n_variant == 10, "the flag's window must win over the tracker's"


def test_the_gated_metric_is_named_in_every_decision():
    """QualityConfig.metric was declared and read nowhere — a decision that does not
    say what it measured cannot be argued with."""
    flag = make(metric="answer_relevance", min_n_per_arm=5)
    tracker = QualityTracker()
    _fill(tracker, "f", "baseline", 200, 0.80)
    _fill(tracker, "f", "experimental", 200, 0.80)

    decision = rollout.check(flag, tracker, now=T0 + timedelta(hours=3))
    assert "answer_relevance" in decision.reason


# ---- feasibility --------------------------------------------------------
def test_a_low_traffic_schedule_is_reported_as_unable_to_gate():
    """A 1% stage at low volume holds forever. Saying so up front is the difference
    between changing a document and debugging an incident."""
    flag = Flag(name="f", quality=QualityConfig(margin=0.03, min_n_per_arm=150))
    report = assess(flag, requests_per_hour=420, eligible_share=0.35)
    assert not report.all_feasible
    assert any(s.stage.percentage == 1 for s in report.blocking)


def test_a_high_traffic_schedule_is_feasible():
    flag = Flag(name="f", quality=QualityConfig(margin=0.03, min_n_per_arm=150))
    assert assess(flag, requests_per_hour=42_000, eligible_share=0.35).all_feasible


# ---- end to end ---------------------------------------------------------
def test_a_good_variant_reaches_live_without_rolling_back():
    flag = make(cooldown_hours=6)
    result = simulate.run(flag, QualityTracker(), 0.80, 0.81,
                          requests_per_tick=3000, ticks=24, start=T0)
    assert result.final_state == "live"
    assert result.rollbacks == 0


def test_a_bad_variant_is_rolled_back_and_eventually_burned():
    flag = make(cooldown_hours=6)
    result = simulate.run(flag, QualityTracker(), 0.80, 0.70,
                          requests_per_tick=3000, ticks=20, start=T0)
    assert result.rollbacks >= 1
    assert result.final_state == "rolled_back"
