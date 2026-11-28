"""
Calibration utilities for rare-event (presence-only) risk models.

The core problem: we train on a downsampled set of negatives, which inflates
predicted probabilities. We correct back to the true population prevalence,
then verify the correction with a reliability diagram.

Nothing here depends on the fire data -- run test_calibration.py to see the
math validated on synthetic data before you download a single byte.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Prior correction
# ---------------------------------------------------------------------------

def logit(p, eps=1e-12):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def prior_correction_offset(n_neg_total, n_neg_kept):
    """
    Offset to ADD to the sample linear predictor to recover population logits.

    If negatives are retained with probability p (positives retained with
    probability 1), then the sampling shifts the log-odds by -ln(p):

        logit_sample = logit_population - ln(p)

    so the correction is:

        logit_population = logit_sample + ln(p)

    Since p < 1, ln(p) < 0, so the correction *lowers* predicted probability --
    which is what we want, because downsampling negatives inflates it.

    This is algebraically identical to the King & Zeng (2001) intercept
    correction; see test_calibration.py for the proof by equivalence.
    """
    if not (0 < n_neg_kept <= n_neg_total):
        raise ValueError("n_neg_kept must be in (0, n_neg_total]")
    p = n_neg_kept / n_neg_total
    return np.log(p)


def king_zeng_offset(tau_population, tau_sample):
    """
    King & Zeng (2001) formulation, kept for cross-checking.

    tau_population: true fraction of positives in the population
    tau_sample:     fraction of positives in the training sample

    Returns the value to ADD to the linear predictor (note the sign: the
    original paper subtracts this quantity from the intercept).
    """
    a = (1 - tau_population) / tau_population
    b = tau_sample / (1 - tau_sample)
    return -np.log(a * b)


def apply_prior_correction(probs_sample, offset):
    """Map sample-space probabilities to population-space probabilities."""
    return expit(logit(probs_sample) + offset)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def brier_score(y_true, probs):
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    return float(np.mean((probs - y_true) ** 2))


def brier_skill_score(y_true, probs, base_rate=None):
    """
    BSS = 1 - BS_model / BS_climatology

    Climatology = predicting the base rate everywhere. For a rare event the
    climatological Brier score is tiny (tau * (1 - tau)), which is exactly why
    a raw Brier score looks "good" for any model and the SKILL score is the
    number worth reporting.
    """
    y_true = np.asarray(y_true, dtype=float)
    tau = float(np.mean(y_true)) if base_rate is None else float(base_rate)
    bs_model = brier_score(y_true, probs)
    bs_clim = tau * (1.0 - tau)
    if bs_clim == 0:
        return float("nan")
    return 1.0 - bs_model / bs_clim


def reliability_curve(y_true, probs, n_bins=10, strategy="quantile"):
    """
    Binned observed frequency vs mean predicted probability.

    strategy="quantile" is strongly recommended here. With a base rate near
    1e-4, uniform-width bins put essentially every prediction in the first bin
    and the diagram tells you nothing.

    Returns (mean_predicted, observed_frequency, bin_counts).
    """
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)

    if strategy == "quantile":
        edges = np.unique(np.quantile(probs, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(probs.min(), probs.max(), n_bins + 1)

    # A constant predictor (e.g. climatology) has no spread. That is a valid
    # forecast, not an error: it is one bin, and its calibration gap is just
    # |predicted - observed|.
    if len(edges) < 2:
        return (np.array([probs.mean()]),
                np.array([y_true.mean()]),
                np.array([len(y_true)]))

    idx = np.clip(np.digitize(probs, edges[1:-1], right=False), 0, len(edges) - 2)

    mean_pred, obs_freq, counts = [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            continue
        mean_pred.append(float(probs[m].mean()))
        obs_freq.append(float(y_true[m].mean()))
        counts.append(n)

    return np.array(mean_pred), np.array(obs_freq), np.array(counts)


def expected_calibration_error(y_true, probs, n_bins=10, strategy="quantile"):
    """Count-weighted mean absolute gap between predicted and observed."""
    mean_pred, obs_freq, counts = reliability_curve(
        y_true, probs, n_bins=n_bins, strategy=strategy
    )
    w = counts / counts.sum()
    return float(np.sum(w * np.abs(mean_pred - obs_freq)))


def plot_reliability(y_true, probs, ax=None, n_bins=10, label=None,
                     diagonal=False, **kw):
    """
    Log-log reliability diagram. Log axes matter: on linear axes every point
    piles into the bottom-left corner at a 5e-4 base rate and the plot is
    unreadable.

    Points BELOW the diagonal = over-confident (predicting more than happens).
    Set diagonal=True on exactly one call per axis.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    mean_pred, obs_freq, counts = reliability_curve(y_true, probs, n_bins=n_bins)

    # Drop empty-observation bins; they plot as spurious drops to zero on a
    # log axis and imply precision the data does not support.
    keep = obs_freq > 0
    ax.plot(mean_pred[keep], obs_freq[keep], "o-", label=label, **kw)

    if diagonal:
        lo, hi = 1e-5, 1e-1
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, zorder=0,
                label="perfectly calibrated")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed frequency")
    return ax


# ---------------------------------------------------------------------------
# Temporal validation
# ---------------------------------------------------------------------------

def forward_chaining_splits(years, n_test=1, min_train=8):
    """
    Expanding-window splits by year. NEVER use a random split on this data --
    fire occurrence is spatially and temporally autocorrelated and a random
    split leaks future weather into training.

    Yields (train_years, test_years) tuples.
    """
    years = sorted(set(int(y) for y in years))
    for i in range(min_train, len(years) - n_test + 1):
        yield years[:i], years[i:i + n_test]
