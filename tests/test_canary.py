"""The gate. If these fail, the rollout is theatre."""

import numpy as np
import pytest

from ai_feature_flags.canary import GateConfig, evaluate_gate, required_n_noninferiority

CFG = GateConfig(margin=0.03, min_n_per_arm=150)


def test_small_samples_hold_where_a_significance_test_would_advance():
    """The inversion this project exists to fix.

    At 200 per arm a two-sided test finds "no significant difference" and a naive gate
    advances — on the absence of evidence. Non-inferiority correctly holds, because a
    3% degradation has not been ruled out.
    """
    verdict = evaluate_gate(160, 200, 160, 200, CFG)
    assert verdict.decision == "hold"
    assert verdict.naive_would_advance is True
    assert verdict.lower_bound < -CFG.margin


def test_enough_data_on_an_equal_variant_advances():
    verdict = evaluate_gate(4000, 5000, 4000, 5000, CFG)
    assert verdict.decision == "advance"
    assert verdict.lower_bound > -CFG.margin


def test_below_the_minimum_never_advances():
    verdict = evaluate_gate(40, 50, 40, 50, CFG)
    assert verdict.decision == "insufficient_data"
    assert verdict.naive_would_advance is True


def test_a_clearly_worse_variant_rolls_back():
    verdict = evaluate_gate(1600, 2000, 1400, 2000, CFG)
    assert verdict.decision == "rollback"


def test_a_better_variant_advances():
    verdict = evaluate_gate(1600, 2000, 1720, 2000, CFG)
    assert verdict.decision == "advance"


def test_the_absolute_floor_overrides_the_comparison():
    """A variant can be no worse than a bad baseline and still be unacceptable."""
    cfg = GateConfig(margin=0.03, min_n_per_arm=150, absolute_floor=0.60)
    verdict = evaluate_gate(1000, 2000, 1000, 2000, cfg)
    assert verdict.decision == "rollback"
    assert "absolute floor" in verdict.reason


def test_rollback_margin_must_be_positive():
    """Zero puts the rollback threshold exactly at the null, where it fires on noise
    at a rate equal to its alpha regardless of sample size."""
    with pytest.raises(ValueError, match="rollback_margin"):
        GateConfig(margin=0.03, rollback_margin=0.0)
    with pytest.raises(ValueError, match="rollback_margin"):
        GateConfig(margin=0.03, rollback_margin=0.05)


def test_the_asymmetry_cannot_be_inverted():
    with pytest.raises(ValueError, match="asymmetry"):
        GateConfig(advance_alpha=0.20, rollback_alpha=0.05)


def test_false_rollback_rate_falls_as_data_accumulates():
    """The bug this guards, measured.

    The first version rolled back on evidence the variant was worse than ZERO. That
    threshold sits at the null, so it fired at ~19% regardless of sample size and did
    not improve with data. With a rollback margin the rate falls as the interval
    tightens, which is the whole point.
    """
    rng = np.random.default_rng(11)

    def rate(n: int) -> float:
        rollbacks = 0
        trials = 1500
        for _ in range(trials):
            baseline = int(rng.binomial(n, 0.80))
            variant = int(rng.binomial(n, 0.80))
            if evaluate_gate(baseline, n, variant, n, CFG).decision == "rollback":
                rollbacks += 1
        return rollbacks / trials

    small, large = rate(300), rate(4000)
    assert small > large, "false rollbacks must fall with more data"
    assert large < 0.05, f"false rollback rate {large:.1%} at n=4000 is still too high"


def test_a_genuinely_worse_variant_is_still_caught_quickly():
    """The asymmetry must not have been traded away for the fix above."""
    rng = np.random.default_rng(12)
    caught = 0
    for _ in range(400):
        baseline = int(rng.binomial(500, 0.80))
        variant = int(rng.binomial(300, 0.72))
        if evaluate_gate(baseline, 500, variant, 300, CFG).decision == "rollback":
            caught += 1
    assert caught / 400 > 0.6


def test_required_sample_size_is_one_sided():
    """Non-inferiority asks a directional question; paying the two-sided price for it
    wastes traffic."""
    from prompt_experiments.stats import required_n_proportions

    one_sided = required_n_noninferiority(0.80, 0.03)
    two_sided = required_n_proportions(0.80, 0.03)
    assert one_sided < two_sided


def test_smaller_margins_need_more_data():
    assert required_n_noninferiority(0.80, 0.01) > required_n_noninferiority(0.80, 0.05) * 5
