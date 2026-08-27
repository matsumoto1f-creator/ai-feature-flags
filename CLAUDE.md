# ai-feature-flags — working notes

Read README.md first. This file is invariants that are easy to break and mistakes
already made once.

## Ground rules

- The SDK must fail to baseline on EVERY path. If you add a branch to `evaluate.py`,
  it needs a fallback. This is the whole safety property.
- `prompt-experiments` supplies the statistics. Do not vendor a second copy of a
  test — one implementation, tested in one place.
- Operator lists (block, then allow) are evaluated before the sampler. Never reorder.
- Never log the value of `SLACK_WEBHOOK_URL` or `ANTHROPIC_API_KEY`.

## Lab notes (what not to try)

- **A declared config field that nothing reads is a claim of capability the code does
  not have.** `QualityConfig.window_size` was documented as "rolling evaluations kept
  per arm" and never reached `QualityTracker` — setting it to 10 retained 500.
  `QualityConfig.metric` was read nowhere. Both were found by grepping for model
  fields never referenced outside their own module; run that grep before shipping.
- **Config must be authoritative at the DECISION point**, not at construction. The
  window is applied where the gate reads stats, so a flag gets its configured window
  regardless of which tracker it was handed.

- **Never set a decision threshold at the null.** Rolling back when the variant is
  "worse than zero" fires at a rate equal to its alpha (measured: 19.4% against an
  identical variant) and does NOT improve with more data. Thresholds need a margin.
  Test: `test_false_rollback_rate_falls_as_data_accumulates`.
- **A continuously-evaluated gate compounds its per-check error rate.** Same shape as
  the peeking bug in prompt-experiments, in the rollback direction. Require the breach
  to hold for N consecutive checks, and reset the streak on any non-breach verdict.
- **Clear the variant's window on rollback.** Otherwise the post-cooldown check reads
  data from before the rollback, "recovers", advances, and flaps forever.
- **A rolled-back flag serves 0%, so it gathers no data.** Resuming traffic must be its
  own explicit transition (`retry`) — waiting for "fresh observations" while serving
  nobody waits forever.
- **Do not let `check()` and `apply()` disagree about the clock.** The decision carries
  `at`; `apply` defaults to it. An injected time in one and wall-clock in the other
  corrupts every cooldown silently.
- **scipy returns numpy scalars.** Cast to `float`/`bool` before they enter a public
  dataclass, or a caller that `json.dumps()` a verdict gets a TypeError.
- **`QualityTracker` caps its window and silently keeps the tail.** Filling 5000 events
  into a 500-event window and expecting 5000 is a test that tests the wrong thing.

## Verify a change

```bash
pytest -q
aiflags gate            # naive column must say ADVANCE at every n; ours must hold early
aiflags check --rph 420 # a 1% first stage at low traffic must be reported as STALL
aiflags demo            # good variant -> live, 0 rollbacks
aiflags demo --variant 0.70   # bad variant -> rollback -> retry -> rollback -> burned
```
