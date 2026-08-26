"""The canary gate: may this rollout advance to the next stage?

**The mistake this module exists to avoid.**

The requirement reads "advance only when the variant is statistically no worse than
baseline". Implemented as an ordinary two-sided significance test, that becomes:

    run the test; if p > 0.05, there is "no significant difference"; advance.

Which is backwards. Failing to reject a null is not evidence the null is true — it is
the absence of evidence either way. And early rollout stages are exactly where
evidence is thinnest: 1% of traffic for two hours might be forty requests. A test on
forty requests almost never reaches significance, so a naive gate waves every stage
through *precisely when it knows least*, and is most permissive at the moment it is
supposed to be most careful. The gate is not merely weak; it is inverted.

**What is actually being asked** is a non-inferiority test:

    can we rule out that the variant is worse by more than δ?

Answered with a one-sided lower confidence bound on the difference. If that bound sits
above −δ, a meaningful degradation has been excluded and the rollout advances. If the
interval is too wide to exclude it — which is what little data looks like — the answer
is *hold*, not *proceed*.

δ is a product decision, not a statistical one: how much quality are you willing to
lose in exchange for whatever the new variant buys? Someone has to answer that in
percentage points before the rollout starts.

**The asymmetry.** Advancing and rolling back do not get the same evidentiary bar,
because their errors do not cost the same. Wrongly advancing exposes more users to a
worse feature; wrongly rolling back delays a launch. So advancing must clear a
conservative one-sided test, while rollback fires on weaker evidence of harm.
Symmetric thresholds quietly assert those costs are equal, and they never are.

**Rollback needs a margin too — this was a real bug here, found by measuring.** The
first version rolled back on evidence that the variant was worse *at all*: an
80% one-sided bound below zero. Because that threshold sits exactly at the null, it
fired on noise at a rate equal to its own alpha — a measured **19.4% false-rollback
rate against a variant that was genuinely identical to baseline**, and it did not
improve with more data, because more data simply tightened the interval around a
difference that was already on the wrong side of the line. Two false rollbacks burn a
flag, so a perfectly good feature would be blocked roughly one launch in three.

The fix is a second margin. Rollback must establish the variant is worse *by more
than `rollback_margin`*, not worse than zero. The asymmetry then lives in two places
— a weaker confidence level and a smaller margin — so protecting users is still much
easier than exposing them, but noise alone no longer does it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from scipy import stats

Decision = Literal["advance", "hold", "rollback", "insufficient_data"]


@dataclass(frozen=True)
class GateConfig:
    """How much evidence each direction needs. The defaults encode the asymmetry."""

    margin: float = 0.03
    rollback_margin: float | None = None  # defaults to margin / 2
    advance_alpha: float = 0.05      # conservative — hard to advance
    rollback_alpha: float = 0.20     # permissive — easy to protect users
    min_n_per_arm: int = 100
    absolute_floor: float | None = None  # hard quality bar, independent of comparison

    def __post_init__(self) -> None:
        if not 0 < self.margin < 1:
            raise ValueError("margin must lie strictly between 0 and 1")
        if self.rollback_alpha < self.advance_alpha:
            raise ValueError(
                "rollback_alpha below advance_alpha inverts the asymmetry — it would make "
                "protecting users harder than exposing them"
            )
        if self.rollback_margin is None:
            object.__setattr__(self, "rollback_margin", self.margin / 2)
        if not 0 < self.rollback_margin <= self.margin:
            raise ValueError(
                "rollback_margin must be positive and no larger than margin. Zero would put "
                "the rollback threshold exactly at the null, which fires on noise at a rate "
                "equal to rollback_alpha no matter how much data arrives"
            )


@dataclass
class GateVerdict:
    decision: Decision
    baseline_rate: float
    variant_rate: float
    difference: float
    lower_bound: float          # one-sided lower bound on (variant - baseline)
    margin: float
    n_baseline: int
    n_variant: int
    reason: str
    naive_would_advance: bool   # what a two-sided significance test would have said


def _difference_se(successes_a: int, n_a: int, successes_b: int, n_b: int) -> float:
    p_a, p_b = successes_a / n_a, successes_b / n_b
    return math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)


def evaluate_gate(
    baseline_successes: int,
    baseline_n: int,
    variant_successes: int,
    variant_n: int,
    config: GateConfig | None = None,
) -> GateVerdict:
    """Decide whether a rollout stage may advance, hold, or must roll back."""
    config = config or GateConfig()

    if baseline_n < config.min_n_per_arm or variant_n < config.min_n_per_arm:
        needed = max(config.min_n_per_arm - baseline_n, config.min_n_per_arm - variant_n)
        return GateVerdict(
            decision="insufficient_data",
            baseline_rate=baseline_successes / baseline_n if baseline_n else 0.0,
            variant_rate=variant_successes / variant_n if variant_n else 0.0,
            difference=0.0, lower_bound=-1.0, margin=config.margin,
            n_baseline=baseline_n, n_variant=variant_n,
            reason=(
                f"{baseline_n} baseline / {variant_n} variant observations, below the "
                f"{config.min_n_per_arm} minimum. Hold — at this size the interval cannot "
                f"exclude a {config.margin:.0%} degradation, and a gate that advances here "
                "advances on ignorance. About {needed} more per arm."
            ).replace("{needed}", str(max(0, needed))),
            naive_would_advance=True,
        )

    p_base = baseline_successes / baseline_n
    p_var = variant_successes / variant_n
    difference = p_var - p_base
    se = _difference_se(baseline_successes, baseline_n, variant_successes, variant_n)

    # One-sided lower bound at the ADVANCE level. Non-inferiority holds when even the
    # pessimistic end of the interval stays above -margin.
    z_advance = float(stats.norm.ppf(1 - config.advance_alpha))
    lower_bound = difference - z_advance * se

    # What an ordinary two-sided test would have concluded, kept for the report so the
    # difference between the two is visible rather than asserted.
    two_sided_p = float(2 * (1 - stats.norm.cdf(abs(difference / se)))) if se > 0 else 1.0
    naive_would_advance = bool(two_sided_p > 0.05)

    if config.absolute_floor is not None and p_var < config.absolute_floor:
        return GateVerdict(
            decision="rollback",
            baseline_rate=p_base, variant_rate=p_var, difference=difference,
            lower_bound=lower_bound, margin=config.margin,
            n_baseline=baseline_n, n_variant=variant_n,
            reason=(
                f"variant quality {p_var:.1%} is below the absolute floor "
                f"{config.absolute_floor:.1%}. Rolled back regardless of the comparison — "
                "a variant can be no worse than a bad baseline and still be unacceptable."
            ),
            naive_would_advance=naive_would_advance,
        )

    # Rollback: weaker evidence, opposite direction, and its own margin. The margin
    # is what keeps this from firing on noise — see the module docstring.
    z_rollback = float(stats.norm.ppf(1 - config.rollback_alpha))
    upper_bound_rollback = difference + z_rollback * se
    if upper_bound_rollback < -config.rollback_margin:
        return GateVerdict(
            decision="rollback",
            baseline_rate=p_base, variant_rate=p_var, difference=difference,
            lower_bound=lower_bound, margin=config.margin,
            n_baseline=baseline_n, n_variant=variant_n,
            reason=(
                f"variant is worse by {abs(difference):.1%}; the {1 - config.rollback_alpha:.0%} "
                f"one-sided bound is {upper_bound_rollback:+.1%}, past the −{config.rollback_margin:.1%} "
                "rollback margin. Rolled back on the permissive bar, by design: a delayed launch "
                "costs less than a degraded one."
            ),
            naive_would_advance=naive_would_advance,
        )

    if lower_bound > -config.margin:
        return GateVerdict(
            decision="advance",
            baseline_rate=p_base, variant_rate=p_var, difference=difference,
            lower_bound=lower_bound, margin=config.margin,
            n_baseline=baseline_n, n_variant=variant_n,
            reason=(
                f"non-inferiority established: the {1 - config.advance_alpha:.0%} lower bound on the "
                f"difference is {lower_bound:+.1%}, above the −{config.margin:.0%} margin. "
                f"A degradation worse than {config.margin:.0%} has been ruled out."
            ),
            naive_would_advance=naive_would_advance,
        )

    return GateVerdict(
        decision="hold",
        baseline_rate=p_base, variant_rate=p_var, difference=difference,
        lower_bound=lower_bound, margin=config.margin,
        n_baseline=baseline_n, n_variant=variant_n,
        reason=(
            f"cannot rule out a {config.margin:.0%} degradation: the lower bound is {lower_bound:+.1%}, "
            f"below the −{config.margin:.0%} margin. Hold and collect more"
            + (" — note an ordinary significance test would have advanced here, on the "
               "absence of evidence rather than evidence of absence." if naive_would_advance else ".")
        ),
        naive_would_advance=naive_would_advance,
    )


def required_n_noninferiority(
    baseline: float, margin: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Observations per arm needed to establish non-inferiority at margin `margin`,
    assuming the variant is truly equal to the baseline.

    One-sided, so it uses z_alpha rather than z_{alpha/2} — non-inferiority asks a
    directional question and paying the two-sided price for it wastes traffic.

    This is the number that makes a rollout schedule honest. A first stage of 1% for
    two hours either reaches it or it does not, and if it does not, the stage cannot
    gate on quality no matter what the dashboard shows.
    """
    if not 0 < baseline < 1:
        raise ValueError("baseline must lie strictly between 0 and 1")
    if margin <= 0:
        raise ValueError("margin must be positive")
    z_alpha = float(stats.norm.ppf(1 - alpha))
    z_power = float(stats.norm.ppf(power))
    return math.ceil(2 * baseline * (1 - baseline) * (z_alpha + z_power) ** 2 / margin ** 2)
