"""Eligibility, applied before the percentage.

Order is the whole design here, and it is not arbitrary:

  1. blocklist   an operator pinned this unit out. Absolute.
  2. allowlist   an operator pinned this unit in. Absolute, skips the sampler.
  3. segment     internal before beta before everyone.
  4. country / metadata  narrowing rules.
  5. percentage  the sampler, last.

Putting the sampler before the operator lists is a real bug with a real shape: the
support engineer who allowlisted a complaining customer watches them keep getting the
old behaviour, because the hash said no.
"""

from __future__ import annotations

from ai_feature_flags.models import SEGMENT_ORDER, EvaluationContext, Stage, Targeting


def eligible(targeting: Targeting, context: EvaluationContext, stage: Stage | None) -> tuple[bool, str]:
    """Whether this unit may be considered for the experimental variant at all."""
    if context.unit_id in targeting.blocklist:
        return False, "unit is on the blocklist"
    if context.unit_id in targeting.allowlist:
        return True, "unit is on the allowlist (bypasses the percentage)"

    if context.segment not in targeting.segments:
        return False, f"segment {context.segment!r} is not in this flag's targeting"

    # A stage aimed at internal users must not leak to everyone just because the
    # percentage happens to be high enough.
    if stage is not None and SEGMENT_ORDER[context.segment] > SEGMENT_ORDER[stage.segment]:
        return False, (
            f"stage targets {stage.segment} and below; {context.segment} is broader"
        )

    if targeting.countries and context.country not in targeting.countries:
        return False, f"country {context.country!r} is not targeted"

    for key, value in targeting.metadata_equals.items():
        if context.metadata.get(key) != value:
            return False, f"metadata {key}={context.metadata.get(key)!r} does not match {value!r}"

    return True, "eligible"


def bypasses_sampler(targeting: Targeting, context: EvaluationContext) -> bool:
    return context.unit_id in targeting.allowlist
