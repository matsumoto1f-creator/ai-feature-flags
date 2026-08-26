# ai-feature-flags

Feature flags for AI features, where "working" is not a boolean.

A traditional flag is on or off and a bug is a crash. An AI feature degrades — quietly,
partially, and only for some users. So a flag here carries a quality definition, a
staged rollout, and an explicit evidence bar for every transition, and it **advances
only when a meaningful degradation has been ruled out** rather than when nobody
managed to prove one.

Built on [prompt-experiments](https://github.com/matsumoto1f-creator/prompt-experiments)
for the statistics — a real dependency, not a vendored copy.

---

## Run it

```bash
pip install -e ".[dev]"
aiflags gate
```

Two variants that are genuinely identical. Should the rollout advance?

```
   n/arm            decision   lower bound   naive test says
      50   insufficient_data      -100.0%           ADVANCE
     150                hold        -7.6%           ADVANCE
     400                hold        -4.7%           ADVANCE
    1000             advance        -2.9%           ADVANCE
    3000             advance        -1.7%           ADVANCE
```

The right-hand column is what an ordinary significance test concludes: no significant
difference, therefore advance — at *every* sample size, including fifty.

```bash
aiflags check --rph 4200      # can your schedule gate at your traffic?
aiflags demo                  # a good variant rolling out
aiflags demo --variant 0.70   # a bad one being caught and burned
```

---

## The inversion this fixes

The requirement reads "advance only when the variant is statistically no worse than
baseline". Implemented as a two-sided significance test, it becomes: *run the test; if
p > 0.05 there is no significant difference; advance.*

Which is backwards. Failing to reject a null is not evidence the null is true — it is
the absence of evidence either way. And early rollout stages are exactly where evidence
is thinnest: 1% of traffic for two hours might be forty requests. A test on forty
requests never reaches significance, so a naive gate **waves every stage through
precisely when it knows least**, and is most permissive at the moment it should be most
careful. The gate is not weak; it is inverted.

What is actually being asked is a **non-inferiority test**: can we rule out that the
variant is worse by more than δ? Answered with a one-sided lower confidence bound. If
the bound sits above −δ, a meaningful degradation is excluded and the rollout advances.
If the interval is too wide to exclude it — which is what little data looks like — the
answer is *hold*.

δ is a product decision, not a statistical one. How much quality are you willing to
lose for what the variant buys? Someone has to answer that in percentage points before
the rollout starts, and a team that cannot has not decided whether they want the
feature.

---

## Three bugs found by measuring, not by reading

**1. Rolling back on "worse than zero" fires on noise forever.** The first version
rolled back when an 80% one-sided bound fell below zero. That threshold sits exactly at
the null, so it triggered at a rate equal to its own alpha — a measured **19.4% false
rollback rate against a variant genuinely identical to baseline** — and did not improve
with more data, because more data only tightened the interval around a difference
already on the wrong side of the line. Two false rollbacks burn a flag, so a perfectly
good feature would be blocked roughly one launch in three.

The fix is a second margin: rollback must establish the variant is worse *by more than
`rollback_margin`*, not worse than zero. The false rate now falls with sample size
(10.1% → 0.4%) while a genuinely worse variant is still caught at 78–100%.

**2. A continuously-evaluated gate compounds its own error rate.** The check runs every
tick, so a 7% per-check false-positive rate becomes near-certain across a rollout's
dozen checks — Project 9's peeking problem in the rollback direction. A rollback now
requires the breach to hold for `sustained_breaches` **consecutive** checks. Any
non-breach verdict resets the streak: consecutive, not merely frequent.

**3. A rollout schedule and a quality gate are coupled, and nobody checks.** "1% for two
hours" sounds careful. At 10,000 requests a day it yields about eight variant
observations — nowhere near enough to rule out a 3% degradation, so the gate holds.
Correctly. Forever. What happens next is the expensive part: the rollout appears stuck,
nobody can see why, and the team concludes the quality gate is broken and turns it off.
The gate was the only part working.

`aiflags check` names every stage that cannot reach its evidence threshold inside its
own window, with the traffic it would need — while the schedule is still a document
rather than an incident.

---

## Other things that are deliberate

**The SDK fails to baseline, always.** Service unreachable, flag missing, malformed
config, an exception in the targeting rules — every path returns baseline. A flag
service that can take down the feature it gates is worse than no flag service. This is
the single most important behaviour in the package and it has its own test.

**Advancing and rolling back have different evidence bars, in different directions.**
Wrongly advancing exposes more users to a worse feature; wrongly rolling back delays a
launch. Symmetric thresholds quietly assert those costs are equal. Advance needs a
conservative one-sided test at α=0.05 against the full margin; rollback fires at α=0.20
against half of it.

**A rollback clears the variant's window.** This is the flapping trap: after a rollback
the variant serves 0%, its window ages out slowly and gradually stops looking bad — not
because anything was fixed, but because it stopped serving. An automation reading that
window after the cooldown advances again, and rolls back again, forever. Re-advancing
has to earn fresh observations under the new configuration.

**Two rollbacks burn the flag.** No further automatic advance at any cooldown. The
automation has now tried twice and been wrong twice; what is needed is a person.

**Operator lists beat the sampler.** Blocklist, then allowlist, then segment, then
narrowing rules, then the percentage — last. The support engineer who allowlisted a
complaining customer must not be overruled by a hash.

**Time in stage is not a statistical condition.** A stage can pass its quality gate and
still hold, because some failures only appear across a full traffic cycle and a quiet
hour is not the same evidence as a busy one.

**A decision carries the clock it was evaluated against.** `check()` takes an injected
time and `apply()` defaults to it, not to wall time. The two silently disagreeing
corrupts every cooldown and dwell calculation downstream — which it did, once.

---

## Layout

```
src/ai_feature_flags/
  models.py       flags, stages, targeting, quality config
  canary.py       the non-inferiority gate and its two margins
  feasibility.py  can this schedule gather the evidence it needs?
  evaluate.py     the client SDK — fails to baseline, always
  targeting.py    eligibility, applied before the percentage
  quality.py      bounded rolling windows, P10 as well as the mean
  rollout.py      the state machine: advance, breach, rollback, retry, burn
  store.py        SQLite
  alerts.py       Slack, with the numbers that caused the decision
  simulate.py     rollouts against a known ground truth
  cli.py          entry point
```

## Known gaps

- No dashboard. The spec asks for React or Streamlit; the CLI covers the same ground.
- Quality scoring is a pluggable callable with a trivial default. A real deployment
  wires in an LLM-as-judge — deliberately not faked here, because a fixture that
  pretends to be a judge invites its numbers being quoted as if they meant something.
- Non-inferiority uses a normal approximation on the difference. Farrington–Manning
  with a constrained MLE variance is more exact at small n, which is where this system
  spends its time; that is the most valuable thing missing.
- Only binary quality metrics gate. Continuous scores are tracked but not yet gated.
- The async evaluator is a synchronous call in-process. Real deployments need the
  queue the spec describes; the interface is shaped for it.
