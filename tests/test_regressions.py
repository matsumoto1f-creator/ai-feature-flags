"""Tests written RED-FIRST against defects found by auditing the shipped code.

Every test in this file was run against the previous implementation and observed to
fail before the fix was written. That is the discipline the audit said was missing:
the guards in this repo were well-conceived, but nobody ever broke the implementation
to watch a guard go red — so several of them could not have.
"""

from datetime import datetime, timedelta, timezone

import pytest

from ai_feature_flags import rollout
from ai_feature_flags.canary import required_n_noninferiority
from ai_feature_flags.models import Flag, QualityConfig, QualityEvent, Stage
from ai_feature_flags.quality import QualityTracker

T0 = datetime(2026, 8, 27, tzinfo=timezone.utc)


def _flag(**quality) -> Flag:
    defaults = {"margin": 0.03, "min_n_per_arm": 5}
    defaults.update(quality)
    return Flag(
        name="f",
        schedule=[Stage(percentage=10, min_hours=0), Stage(percentage=50, min_hours=0)],
        quality=QualityConfig(**defaults),
    )


def _fill(tracker: QualityTracker, n: int, rate: float = 1.0, metric: str = "quality") -> None:
    for variant in ("baseline", "experimental"):
        for i in range(n):
            tracker.record(QualityEvent(
                id=f"{metric}{variant}{i}", flag_name="f", unit_id=str(i), variant=variant,
                score=1.0, passed=(i % 100) < rate * 100, at=T0, metric=metric))


def test_a_paused_rollout_is_not_advanced_by_the_next_tick():
    """RED against the previous code: pause() set state='paused', but check()'s
    early-return set was ("off","live","shadow") plus "rolled_back". A paused flag fell
    through to the gate, returned advance, and apply() set it back to rolling_out.

    A human freezing a rollout mid-incident had it silently un-frozen one tick later —
    one-signed toward more traffic on the variant, in exactly the situation pause
    exists for.
    """
    flag = _flag()
    rollout.start(flag, now=T0)
    tracker = QualityTracker()
    _fill(tracker, 400)

    rollout.pause(flag)
    assert flag.state == "paused"

    decision = rollout.check(flag, tracker, now=T0 + timedelta(hours=3))
    rollout.apply(decision, tracker)

    assert decision.action == "hold"
    assert flag.state == "paused", "a paused rollout must stay paused"
    assert flag.stage_index == 0
    assert "paused" in decision.reason.lower()


def test_resume_is_the_only_way_out_of_paused():
    flag = _flag()
    rollout.start(flag, now=T0)
    rollout.pause(flag)
    rollout.resume(flag, now=T0)
    assert flag.state == "rolling_out"


def test_a_flag_can_ask_for_a_window_LARGER_than_the_default():
    """RED against the previous code, and against my own fix for it.

    The first fix applied the flag's window at the READ site, which narrows correctly
    (10 -> 10) and cannot widen: QualityWindow.add() popped at its own size of 500, so
    a flag asking for 2199 still got 500. Only the direction that was easy to test
    worked — which is the same blind spot the fix was written to remove.
    """
    needed = required_n_noninferiority(0.80, 0.03)
    assert needed > 500, "this test is only meaningful while the default is smaller"

    flag = _flag(window_size=needed)
    rollout.start(flag, now=T0)
    tracker = rollout.tracker_for(flag)
    _fill(tracker, needed)

    assert tracker.stats("f", "experimental").n == needed


def test_the_gate_can_actually_establish_non_inferiority():
    """RED: at the largest n the old window could hold, an identical variant read
    `hold` with a lower bound of -4.16% against a -3.00% margin. The only route past
    the gate was a favourable noise draw."""
    needed = required_n_noninferiority(0.80, 0.03)
    flag = _flag(window_size=needed, min_n_per_arm=100)
    rollout.start(flag, now=T0)
    tracker = rollout.tracker_for(flag)
    _fill(tracker, needed, rate=0.80)

    decision = rollout.check(flag, tracker, now=T0 + timedelta(hours=1))
    assert decision.verdict is not None
    assert decision.verdict.decision == "advance", decision.reason
    assert decision.verdict.lower_bound > -flag.quality.margin


def test_advancing_requires_sustained_evidence_just_as_rollback_does():
    """RED: rollback required `sustained_breaches` consecutive checks; advance
    returned on a single one. An identical variant advanced at least once across
    twelve checks 98.8% of the time. The asymmetry ran the wrong way — it was harder
    to protect users than to expose them.
    """
    flag = _flag(window_size=3000, min_n_per_arm=100, sustained_breaches=3)
    rollout.start(flag, now=T0)
    tracker = rollout.tracker_for(flag)
    _fill(tracker, 3000, rate=0.80)

    first = rollout.check(flag, tracker, now=T0 + timedelta(hours=1))
    rollout.apply(first, tracker)
    assert first.action == "hold", "one good check must not be enough to advance"
    assert flag.stage_index == 0

    for _ in range(flag.quality.sustained_advances - 1):
        decision = rollout.check(flag, tracker, now=T0 + timedelta(hours=1))
        rollout.apply(decision, tracker)
    assert flag.stage_index == 1


def test_a_single_bad_check_resets_the_advance_streak():
    flag = _flag(window_size=3000, min_n_per_arm=100)
    rollout.start(flag, now=T0)
    tracker = rollout.tracker_for(flag)
    _fill(tracker, 3000, rate=0.80)
    rollout.apply(rollout.check(flag, tracker, now=T0 + timedelta(hours=1)), tracker)
    assert flag.consecutive_advances == 1

    tracker.window("f", "experimental").events.clear()
    _fill(tracker, 3000, rate=0.50)      # variant collapses
    rollout.apply(rollout.check(flag, tracker, now=T0 + timedelta(hours=1)), tracker)
    assert flag.consecutive_advances == 0


def test_the_configured_metric_actually_selects_what_is_measured():
    """RED: `metric` was interpolated into the decision string and gated on nothing.
    Naming a value in a log line is not reading it — the claim that decisions 'named
    the metric they gated on' was true only of the string."""
    flag = _flag(metric="answer_relevance", window_size=1000, min_n_per_arm=50)
    rollout.start(flag, now=T0)
    tracker = rollout.tracker_for(flag)

    _fill(tracker, 400, rate=0.20, metric="latency")          # a DIFFERENT metric
    decision = rollout.check(flag, tracker, now=T0 + timedelta(hours=1))
    assert decision.verdict.decision == "insufficient_data", (
        "events for another metric must not be counted")

    _fill(tracker, 400, rate=0.80, metric="answer_relevance")
    decision = rollout.check(flag, tracker, now=T0 + timedelta(hours=1))
    assert decision.verdict.n_variant == 400, "only the configured metric counts"
