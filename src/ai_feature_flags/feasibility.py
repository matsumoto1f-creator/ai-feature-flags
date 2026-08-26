"""Can this rollout schedule actually gate on quality?

**The failure this exists to prevent, which has no error message of its own.**

A staged schedule and a quality gate are coupled, and schedules are almost always
written without checking the two are compatible. A first stage of "1% of traffic for
two hours" sounds careful. At 10,000 requests a day it yields about eight variant
observations — nowhere near enough to rule out a 3% degradation, so the gate holds.
Correctly. Forever.

What happens next is the expensive part: the rollout appears stuck, nobody can see
why, and the team concludes the quality gate is broken and turns it off. The gate was
the only part working.

So the schedule is checked before the rollout starts, and every stage that cannot
reach its evidence threshold inside its own time window is named, with the traffic it
would need. A schedule that cannot gate is a schedule that should be changed — longer
stages, larger percentages, or a wider margin — while it is still a document rather
than an incident.
"""

from __future__ import annotations

from dataclasses import dataclass

from ai_feature_flags.canary import required_n_noninferiority
from ai_feature_flags.models import Flag, Stage


@dataclass
class StageFeasibility:
    index: int
    stage: Stage
    variant_observations: float
    needed: int
    feasible: bool
    note: str


@dataclass
class ScheduleFeasibility:
    requests_per_hour: float
    stages: list[StageFeasibility]
    powered_n: int

    @property
    def all_feasible(self) -> bool:
        return all(s.feasible for s in self.stages)

    @property
    def blocking(self) -> list[StageFeasibility]:
        return [s for s in self.stages if not s.feasible]


def assess(flag: Flag, requests_per_hour: float, eligible_share: float = 1.0) -> ScheduleFeasibility:
    """Check every stage against the traffic it will actually see.

    `eligible_share` is the fraction of traffic passing targeting before the
    percentage applies — an internal-only first stage sees a slice of a slice, and
    forgetting the first slice is how a schedule looks fine on paper.
    """
    powered = required_n_noninferiority(
        baseline=0.8, margin=flag.quality.margin, alpha=flag.quality.advance_alpha
    )
    threshold = max(flag.quality.min_n_per_arm, 1)

    stages: list[StageFeasibility] = []
    for index, stage in enumerate(flag.schedule):
        # A stage with no minimum dwell still gates — it is simply evaluated on the
        # first tick that has enough data. Measuring it over a zero-length window
        # would report every such stage as stalled, which is the opposite of true.
        window_hours = stage.min_hours if stage.min_hours > 0 else 1.0
        observations = requests_per_hour * window_hours * eligible_share * (stage.percentage / 100)
        feasible = observations >= threshold

        if feasible and observations < powered:
            note = (
                f"clears the {threshold}-observation minimum, but {powered} per arm is what "
                f"a {flag.quality.margin:.0%} margin needs at 80% power. This stage can pass on "
                "a favourable draw rather than on established non-inferiority."
            )
        elif feasible:
            note = "enough traffic to establish non-inferiority at this margin"
        else:
            hours_needed = threshold / max(observations / window_hours, 1e-9)
            note = (
                f"only ~{observations:.0f} variant observations in {window_hours:g}h — "
                f"below the {threshold} minimum, so this stage will hold indefinitely. "
                f"It needs about {hours_needed:.0f}h at this traffic, or a larger percentage."
            )

        stages.append(StageFeasibility(index, stage, observations, threshold, feasible, note))

    return ScheduleFeasibility(requests_per_hour, stages, powered)
