"""The rollout state machine.

    off -> rolling_out -> ... -> live
             |      ^
             v      |
          paused ---+
             |
             v
        rolled_back  --(cooldown, fresh data)--> rolling_out   [twice = burned]

**The flapping trap, and why the variant window is cleared on rollback.**

A rollback sets traffic to 0%. The variant stops serving. Its rolling window still
holds the observations from just before the rollback — which will age out slowly and,
meanwhile, gradually stop looking bad as the worst entries fall off the end. An
automation that re-checks after the cooldown reads that window, sees acceptable
numbers, and advances again. It then rolls back again, for the same reason, forever.

The numbers "recovered" because the variant stopped serving, not because anything was
fixed. So a rollback clears the variant's window: re-advancing has to earn a fresh
`min_n_per_arm` observations under the new configuration, and cannot inherit evidence
from before the thing that caused the rollback.

Two rollbacks and the flag is **burned** — no further automatic advance, at any
cooldown. At that point the automation has tried twice and been wrong twice, and what
is needed is a person, not a third attempt.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from ai_feature_flags.canary import GateConfig, GateVerdict, evaluate_gate
from ai_feature_flags.models import Flag, RolloutEvent
from ai_feature_flags.quality import QualityTracker

MAX_ROLLBACKS = 2


@dataclass
class RolloutDecision:
    action: str        # advance | hold | breach | rollback | retry | complete | blocked
    flag: Flag
    verdict: GateVerdict | None
    reason: str
    event: RolloutEvent | None = None
    # The clock `check` used. `apply` defaults to it so the two can never disagree —
    # a decision evaluated against an injected time being applied at wall-clock time
    # silently corrupts every cooldown and dwell calculation downstream.
    at: datetime | None = None


def tracker_for(flag: Flag) -> QualityTracker:
    """A tracker sized for this flag's configured window.

    Capacity has to be right at the WRITE side: a read-site limit can narrow a window
    but never widen one, because the events it would need were already dropped.
    """
    return QualityTracker(size=flag.quality.window_size)


def gate_config(flag: Flag) -> GateConfig:
    q = flag.quality
    return GateConfig(
        margin=q.margin,
        advance_alpha=q.advance_alpha,
        rollback_alpha=q.rollback_alpha,
        min_n_per_arm=q.min_n_per_arm,
        absolute_floor=q.absolute_floor,
    )


def check(
    flag: Flag,
    tracker: QualityTracker,
    now: datetime | None = None,
    window_hours: float | None = None,
) -> RolloutDecision:
    """Evaluate one rollout tick. Pure: returns what should happen, changes nothing."""
    now = now or datetime.now(timezone.utc)

    if flag.state == "paused":
        # A human froze this rollout. Falling through to the gate would let the next
        # tick advance it — one-signed toward more traffic on the variant, in exactly
        # the situation pause exists for. Only resume() leaves this state.
        return RolloutDecision(
            "hold", flag, None,
            f"flag is paused at {flag.percentage:g}% — held until someone resumes it. "
            "A pause is not a slow advance.", at=now)

    if flag.state in ("off", "live", "shadow"):
        return RolloutDecision("hold", flag, None, f"flag is {flag.state}; nothing to advance", at=now)

    if flag.state == "rolled_back":
        # A rolled-back flag serves 0% — so the variant gathers no data, and waiting
        # for "fresh observations" would wait forever. Resuming traffic is therefore
        # its own explicit transition once the cooldown expires, not something that
        # falls out of the gate check.
        if flag.burned:
            return RolloutDecision(
                "blocked", flag, None,
                f"flag was rolled back {flag.rollback_count} times and is burned. "
                "Automatic advance is disabled — this needs a person to look at the variant, "
                "not another attempt.",
                at=now,
            )
        if flag.last_rollback_at and now < flag.last_rollback_at + timedelta(hours=flag.quality.cooldown_hours):
            remaining = (flag.last_rollback_at + timedelta(hours=flag.quality.cooldown_hours) - now)
            return RolloutDecision(
                "hold", flag, None,
                f"cooling down after a rollback — {remaining.total_seconds() / 3600:.1f}h remaining",
                at=now,
            )
        return RolloutDecision(
            "retry", flag, None,
            f"cooldown elapsed after rollback {flag.rollback_count} of {MAX_ROLLBACKS}. "
            "Resuming traffic at the first stage; the variant's window was cleared, so the "
            "next decision will rest entirely on observations gathered from here.",
            at=now,
        )

    window = flag.quality.window_size
    metric = flag.quality.metric
    # Grow the window if this flag needs more history than the tracker was built with.
    tracker.ensure_size(window)
    baseline = tracker.stats(flag.name, "baseline", hours=window_hours, now=now,
                             limit=window, metric=metric)
    variant = tracker.stats(flag.name, "experimental", hours=window_hours, now=now,
                            limit=window, metric=metric)

    verdict = evaluate_gate(
        baseline.passes, baseline.n, variant.passes, variant.n, gate_config(flag)
    )

    if verdict.decision == "rollback":
        # A single bad check is not enough. See QualityConfig.sustained_breaches:
        # the gate runs continuously, so one check's false-positive rate compounds
        # across a rollout unless the breach has to persist.
        needed = max(1, flag.quality.sustained_breaches)
        if flag.consecutive_breaches + 1 < needed:
            return RolloutDecision(
                "breach", flag, verdict,
                f"[{metric}] rollback condition met ({flag.consecutive_breaches + 1} of {needed} consecutive "
                f"checks). Holding traffic flat until it persists or clears. {verdict.reason}",
                at=now,
            )
        return RolloutDecision("rollback", flag, verdict, f"[{metric}] {verdict.reason}", at=now)

    if verdict.decision in ("hold", "insufficient_data"):
        return RolloutDecision("hold", flag, verdict, f"[{metric}] {verdict.reason}", at=now)

    # The gate says advance. Time in stage is a separate, non-statistical condition:
    # a quiet hour is not the same evidence as a busy one, and some failures only
    # appear across a daily traffic cycle.
    stage = flag.current_stage
    if stage and flag.stage_entered_at:
        # max(0, ...) because a clock skew or an injected time should not read as a
        # stage that has run for negative hours.
        elapsed = max(0.0, (now - flag.stage_entered_at).total_seconds() / 3600)
        if elapsed < stage.min_hours:
            return RolloutDecision(
                "hold", flag, verdict,
                f"[{metric}] quality gate passed, but this stage has run {elapsed:.1f}h of its "
                f"{stage.min_hours:g}h minimum. Time in stage is not a statistical condition — "
                "it is there because some failures only show up across a full traffic cycle.",
                at=now,
            )

    if flag.is_final_stage:
        return RolloutDecision("complete", flag, verdict, f"[{metric}] final stage passed. {verdict.reason}", at=now)

    needed_advances = max(1, flag.quality.sustained_advances)
    if flag.consecutive_advances + 1 < needed_advances:
        return RolloutDecision(
            "hold", flag, verdict,
            f"[{metric}] gate passed ({flag.consecutive_advances + 1} of {needed_advances} "
            f"consecutive checks). Advancing needs sustained evidence for the same reason "
            f"rollback does — a single favourable check is a draw, not a result. {verdict.reason}",
            at=now)

    return RolloutDecision("advance", flag, verdict, f"[{metric}] {verdict.reason}", at=now)


def apply(decision: RolloutDecision, tracker: QualityTracker, actor: str = "auto",
          now: datetime | None = None) -> Flag:
    """Apply a decision to the flag. This is the only place flag state changes.

    `now` defaults to the clock the decision was evaluated against, not to wall time.
    """
    now = now or decision.at or datetime.now(timezone.utc)
    flag = decision.flag

    # Any verdict other than a breach clears the streak — the condition has to be
    # consecutive, not merely frequent.
    if decision.action == "breach":
        flag.consecutive_breaches += 1
        flag.consecutive_advances = 0
        return flag
    flag.consecutive_breaches = 0

    # A hold that came from a passing gate is an advance-streak tick; anything else
    # resets it. Consecutive, not merely frequent — the same rule as breaches.
    if decision.action == "hold" and decision.verdict is not None:
        if decision.verdict.decision == "advance":
            flag.consecutive_advances += 1
        else:
            flag.consecutive_advances = 0
        return flag
    if decision.action != "advance":
        flag.consecutive_advances = 0

    if decision.action == "advance":
        flag.consecutive_advances = 0
        previous = flag.stage_index
        flag.stage_index += 1
        flag.state = "rolling_out"
        flag.stage_entered_at = now
        decision.event = RolloutEvent(
            flag_name=flag.name, action="advance", from_stage=previous,
            to_stage=flag.stage_index, actor=actor, reason=decision.reason, at=now,
        )

    elif decision.action == "complete":
        previous = flag.stage_index
        flag.state = "live"
        decision.event = RolloutEvent(
            flag_name=flag.name, action="complete", from_stage=previous,
            to_stage=previous, actor=actor, reason=decision.reason, at=now,
        )

    elif decision.action == "retry":
        previous = flag.stage_index
        flag.state = "rolling_out"
        flag.stage_index = 0
        flag.stage_entered_at = now
        decision.event = RolloutEvent(
            flag_name=flag.name, action="retry", from_stage=previous, to_stage=0,
            actor=actor, reason=decision.reason, at=now,
        )

    elif decision.action == "rollback":
        previous = flag.stage_index
        flag.state = "rolled_back"
        flag.stage_index = 0
        flag.rollback_count += 1
        flag.consecutive_breaches = 0
        flag.last_rollback_at = now
        flag.burned = flag.rollback_count >= MAX_ROLLBACKS
        # See the module docstring: the variant's window described a configuration
        # that is no longer serving, and must not be inherited by the next attempt.
        tracker.window(flag.name, "experimental").events.clear()
        decision.event = RolloutEvent(
            flag_name=flag.name, action="rollback", from_stage=previous, to_stage=0,
            actor=actor, reason=decision.reason, at=now,
        )

    return flag


def start(flag: Flag, now: datetime | None = None, actor: str = "unknown") -> Flag:
    if flag.burned:
        raise ValueError(
            f"{flag.name} is burned after {flag.rollback_count} rollbacks — "
            "clear it deliberately rather than restarting the same rollout"
        )
    flag.state = "rolling_out"
    flag.stage_index = 0
    flag.stage_entered_at = now or datetime.now(timezone.utc)
    return flag


def pause(flag: Flag) -> Flag:
    """Freeze at the current percentage. Distinct from rollback: pause keeps the
    variant serving the users who already have it, rollback takes it away."""
    if flag.state == "rolling_out":
        flag.state = "paused"
    return flag


def resume(flag: Flag, now: datetime | None = None) -> Flag:
    if flag.state == "paused":
        flag.state = "rolling_out"
        flag.stage_entered_at = now or datetime.now(timezone.utc)
    return flag


def force_rollback(flag: Flag, tracker: QualityTracker, reason: str,
                   now: datetime | None = None) -> Flag:
    decision = RolloutDecision("rollback", flag, None, reason, at=now)
    return apply(decision, tracker, actor="human", now=now)
