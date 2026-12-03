"""
Fit, correct, recalibrate, evaluate.

The headline figure of the whole project comes out of run_experiment():
three reliability curves on one axis --
    raw GBM (badly miscalibrated)
    + prior correction (right magnitude, imperfect shape)
    + isotonic (calibrated)
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.calibration import (
    apply_prior_correction,
    brier_score,
    brier_skill_score,
    expected_calibration_error,
    prior_correction_offset,
)

# The synthetic generator mimics Daymet, which carries vapour pressure but no
# wind. The real Open-Meteo pull carries wind and gusts but no vapour
# pressure, using et0 (reference evapotranspiration) as the atmospheric-demand
# term instead -- it folds temperature, humidity, radiation and wind into one
# number and is a stronger fire-weather variable than VPD alone.
#
# Wind is the headline addition: this project documented its absence as the
# single largest gap, and the real path closes it.
SHARED_FEATURES = [
    "prcp", "tmax", "tmin", "srad",
    "precip_30d", "precip_60d", "precip_90d", "days_since_rain",
    "elevation", "doy_sin", "doy_cos",
]
SPATIAL = ["cell_rate_log", "nbr_rate_log"]
SYNTHETIC_EXTRA = ["vpd"]
REAL_EXTRA = ["tmean", "wind_max", "gust_max", "et0"]

FEATURES = SHARED_FEATURES + SYNTHETIC_EXTRA      # default: synthetic path


def features_for(df):
    """Use whichever of the two feature sets this frame actually carries."""
    cols = set(df.columns)
    extra = [c for c in SPATIAL + SYNTHETIC_EXTRA + REAL_EXTRA if c in cols]
    return [c for c in SHARED_FEATURES if c in cols] + extra


def add_seasonality(df):
    df = df.copy()
    doy = pd.to_datetime(df["date"]).dt.day_of_year
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def fit_logistic(train, features=FEATURES):
    X = train[features].to_numpy()
    mu, sd = X.mean(0), X.std(0) + 1e-9
    clf = LogisticRegression(max_iter=2000).fit((X - mu) / sd, train["y"])
    return {"clf": clf, "mu": mu, "sd": sd, "features": features}


def predict_logistic(m, df):
    X = (df[m["features"]].to_numpy() - m["mu"]) / m["sd"]
    return m["clf"].predict_proba(X)[:, 1]


def fit_gbm(train, features=FEATURES, **kw):
    import lightgbm as lgb

    # Deliberately small. With ~800 positives a 400-tree, 31-leaf model
    # overfits badly and loses to plain logistic regression. Capacity has to
    # match the number of POSITIVES, not the number of rows.
    params = dict(
        objective="binary", n_estimators=150, learning_rate=0.05,
        num_leaves=8, min_child_samples=200, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=5.0, verbosity=-1,
    )
    params.update(kw)
    return lgb.LGBMClassifier(**params).fit(train[features], train["y"])


def run_experiment(sample, full_eval, sampling_info,
                   train_years, calib_years, test_years):
    """
    sample      : downsampled training rows (has 'y', features, 'date')
    full_eval   : COMPLETE un-downsampled panel for calib+test years
    sampling_info : dict from downsample_negatives()

    Returns (results_df, predictions_dict).
    """
    sample = add_seasonality(sample)
    full_eval = add_seasonality(full_eval)

    feats = features_for(sample)
    print(f"      {len(feats)} features: {', '.join(feats)}")

    yr = lambda d: pd.to_datetime(d["date"]).dt.year

    train = sample[yr(sample).isin(train_years)]
    calib = full_eval[yr(full_eval).isin(calib_years)]
    test = full_eval[yr(full_eval).isin(test_years)]

    offset = prior_correction_offset(
        sampling_info["n_neg_total"], sampling_info["n_neg_kept"]
    )

    preds, rows = {}, []

    def score(name, y, p):
        # DISCRIMINATION (auc, pr_auc, lift) and CALIBRATION (bss, ece) are
        # different properties and a model needs both. Prior correction is
        # monotonic, so it leaves auc/pr_auc/lift untouched while changing
        # bss/ece completely -- which is precisely the point: two rows here
        # can share an identical AUC while one is deployable and the other
        # would de-energize circuits ten times too often.
        from sklearn.metrics import average_precision_score, roc_auc_score
        y = np.asarray(y)
        k = max(int(0.01 * len(p)), 1)
        top = np.argsort(-np.asarray(p))[:k]
        rows.append({
            "model": name,
            "bss": brier_skill_score(y, p),
            "ece": expected_calibration_error(y, p),
            "auc": roc_auc_score(y, p) if 0 < y.mean() < 1 else float("nan"),
            "pr_auc": average_precision_score(y, p) if y.sum() else float("nan"),
            "lift_top1pct": float(y[top].mean() / y.mean()) if y.mean() else float("nan"),
            "mean_pred": float(np.mean(p)),
            "base_rate": float(np.mean(y)),
            "brier": brier_score(y, p),
        })

    y_test = test["y"].to_numpy()

    # Climatology baseline: predict the training-period base rate every day,
    # everywhere. BSS is defined against this, so it must score ~0.
    score("climatology", y_test,
          np.full(len(test), sampling_info["true_base_rate"]))

    # Logistic, prior-corrected
    lm = fit_logistic(train, features=feats)
    p = apply_prior_correction(predict_logistic(lm, test), offset)
    preds["logistic + prior"] = p
    score("logistic + prior", y_test, p)

    # GBM, three stages
    gbm = fit_gbm(train, features=feats)

    p_raw = gbm.predict_proba(test[feats])[:, 1]
    preds["gbm raw"] = p_raw
    score("gbm raw", y_test, p_raw)

    p_pri = apply_prior_correction(p_raw, offset)
    preds["gbm + prior"] = p_pri
    score("gbm + prior", y_test, p_pri)

    # Isotonic fitted on the un-downsampled calibration years, applied to test.
    # Fitting on un-downsampled data is what makes this honest -- isotonic on a
    # downsampled set would just re-learn the wrong prevalence.
    p_cal_in = apply_prior_correction(
        gbm.predict_proba(calib[feats])[:, 1], offset
    )
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal_in, calib["y"])
    p_iso = iso.predict(p_pri)
    preds["gbm + prior + isotonic"] = p_iso
    score("gbm + prior + isotonic", y_test, p_iso)

    return pd.DataFrame(rows), preds


def headline_figure(y_test, preds, out_path="reliability.png", auc=None):
    """The one figure that goes at the top of the README."""
    import matplotlib.pyplot as plt
    from src.calibration import plot_reliability

    fig, ax = plt.subplots(figsize=(6.5, 6))
    base = float(np.mean(y_test))

    series = [
        ("gbm raw", "trained on downsampled data (uncorrected)"),
        ("gbm + prior", "+ prior correction"),
        ("gbm + prior + isotonic", "+ isotonic recalibration"),
    ]
    for i, (name, nice) in enumerate(series):
        if name in preds:
            plot_reliability(y_test, preds[name], ax=ax, label=nice,
                             diagonal=(i == 0))

    ax.axvline(base, color="grey", lw=0.8, ls=":", zorder=0)
    ax.text(base, 1.3e-5, "  base rate", color="grey", fontsize=8, rotation=90,
            va="bottom")

    ax.set_title("Points below the dashed line = over-confident", fontsize=11)
    fig.suptitle("Reliability of predicted ignition probability",
                 fontsize=13, y=0.97)

    # The whole argument in one annotation: prior correction is monotonic, so
    # every curve here has the SAME AUC. Discrimination cannot tell them
    # apart; only calibration can.
    if auc is not None:
        ax.text(0.98, 0.03,
                f"All three curves share AUC = {auc:.3f}\n"
                f"ranking is identical; only the scale differs",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="grey",
                          alpha=0.9))
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
