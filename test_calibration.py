"""
Validates the prior-correction math on synthetic data.

Run this FIRST -- before downloading any fire data. It takes ~5 seconds and
proves the piece of the project most likely to be silently wrong.

    python test_calibration.py
"""

import numpy as np

from src.calibration import (
    apply_prior_correction,
    brier_skill_score,
    expected_calibration_error,
    king_zeng_offset,
    prior_correction_offset,
    expit,
)


def test_offset_formulations_agree():
    """Our ln(p) offset == King & Zeng's intercept correction."""
    n_pos, n_neg_total, n_neg_kept = 500, 2_000_000, 50_000

    ours = prior_correction_offset(n_neg_total, n_neg_kept)
    kz = king_zeng_offset(
        tau_population=n_pos / (n_pos + n_neg_total),
        tau_sample=n_pos / (n_pos + n_neg_kept),
    )
    assert np.isclose(ours, kz), f"{ours} != {kz}"
    assert ours < 0, "correction must lower predicted probability"
    print(f"  offset agreement OK   ln(p) = {ours:.4f}")


def test_correction_recovers_base_rate():
    """
    Simulate the real pipeline:
      1. generate a population with a rare outcome
      2. keep all positives, downsample negatives
      3. fit on the sample -> predictions are badly inflated
      4. apply prior correction -> predictions calibrated at true base rate
    """
    rng = np.random.default_rng(0)
    n = 2_000_000

    x = rng.normal(size=n)
    true_logit = -9.0 + 1.2 * x          # base rate ~1e-4, like daily ignition
    y = rng.random(n) < expit(true_logit)

    tau_true = y.mean()
    print(f"  population base rate  = {tau_true:.3e}")

    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    keep = rng.choice(neg, size=len(pos) * 100, replace=False)   # 100:1
    idx = np.concatenate([pos, keep])

    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression().fit(x[idx, None], y[idx])

    # Evaluate on the FULL population (this is the design the project uses:
    # downsample to train, evaluate un-downsampled).
    p_raw = clf.predict_proba(x[:, None])[:, 1]
    offset = prior_correction_offset(len(neg), len(keep))
    p_corr = apply_prior_correction(p_raw, offset)

    print(f"  mean pred, uncorrected = {p_raw.mean():.3e}  "
          f"({p_raw.mean() / tau_true:.0f}x too high)")
    print(f"  mean pred, corrected   = {p_corr.mean():.3e}")

    assert p_raw.mean() > 20 * tau_true, "expected large inflation before correction"
    assert 0.8 < p_corr.mean() / tau_true < 1.25, "correction failed to recover base rate"

    ece_raw = expected_calibration_error(y, p_raw)
    ece_corr = expected_calibration_error(y, p_corr)
    print(f"  ECE  {ece_raw:.5f} -> {ece_corr:.5f}")
    assert ece_corr < ece_raw / 5

    print(f"  BSS (corrected)        = {brier_skill_score(y, p_corr):.4f}")


def test_bss_zero_for_climatology():
    """Predicting the base rate everywhere must score exactly 0 skill."""
    rng = np.random.default_rng(1)
    y = rng.random(200_000) < 1e-3
    bss = brier_skill_score(y, np.full(len(y), y.mean()))
    assert abs(bss) < 1e-9, bss
    print(f"  climatology BSS        = {bss:.2e}  (correctly ~0)")


if __name__ == "__main__":
    print("\ntest_offset_formulations_agree")
    test_offset_formulations_agree()
    print("\ntest_correction_recovers_base_rate")
    test_correction_recovers_base_rate()
    print("\ntest_bss_zero_for_climatology")
    test_bss_zero_for_climatology()
    print("\nAll checks passed.\n")
