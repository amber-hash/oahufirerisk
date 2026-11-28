"""
Aggregate cell-day ignition probabilities to CIRCUIT-day risk, and turn that
into a de-energization threshold.

Why this module exists
----------------------
Nobody decides anything about one square kilometre on one day. A utility
decides about a CIRCUIT on a day: de-energize this line, or don't. A
distribution circuit spans tens to hundreds of square kilometres, so the
decision-relevant quantity is

    P(at least one ignition anywhere on this circuit today)

which, treating cells as conditionally independent given weather, is

    1 - PROD(1 - p_i)   over the cells the circuit serves.

This is also where calibration stops being an abstract virtue. Tiny per-cell
errors compound multiplicatively across hundreds of cells, so a model that is
16x over-confident per cell produces circuit-level numbers that are not
slightly wrong but useless -- it flags every circuit every day, including in
the rain. See compare_raw_vs_calibrated().

Independence caveat
-------------------
Cells on one circuit share weather, so ignitions are positively correlated and
the independence assumption OVERSTATES P(at least one). The number is a useful
upper bound and the right shape for threshold reasoning, not a calibrated
circuit-level forecast. A copula or a conditional-random-field model would do
better; that is out of scope here and stated as a limitation.
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------

def assign_circuits(cells, n_circuits=12, seed=3):
    """
    Group cells into contiguous-ish circuits by k-means on position.

    Real circuit geometry comes from the utility's GIS and is not public, so
    this is a stand-in whose only job is to produce spatially coherent groups
    of plausible size. With real data you would join to the actual circuit
    shapefile and this function disappears.

    Returns cells with a 'circuit_id' column.
    """
    from sklearn.cluster import KMeans

    xy = cells[["lon", "lat"]].to_numpy()
    # scale lon so clusters are roughly isotropic in km, not degrees
    xy = np.column_stack([xy[:, 0] * np.cos(np.deg2rad(xy[:, 1].mean())), xy[:, 1]])

    km = KMeans(n_clusters=n_circuits, n_init=10, random_state=seed).fit(xy)
    out = cells.copy()
    out["circuit_id"] = km.labels_
    return out


def circuit_sizes(cells):
    return cells.groupby("circuit_id").size().rename("n_cells")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_to_circuit_days(df, prob_col="p", label_col="y"):
    """
    df must have: circuit_id, date, <prob_col>, and optionally <label_col>.

    Returns one row per circuit-day with:
      p_any    P(>=1 ignition on the circuit that day)
      n_cells  cells on that circuit
      y_any    1 if any ignition actually occurred (if labels present)

    Computed in log space: PROD(1-p) over hundreds of tiny p underflows and
    loses precision if done directly.
    """
    d = df.copy()
    d["log1m"] = np.log1p(-np.clip(d[prob_col].to_numpy(), 0, 1 - 1e-12))

    agg = {"log1m": "sum", prob_col: "size"}
    if label_col in d.columns:
        agg[label_col] = "max"

    g = d.groupby(["circuit_id", "date"]).agg(agg)
    g = g.rename(columns={prob_col: "n_cells", label_col: "y_any"})
    g["p_any"] = 1.0 - np.exp(g["log1m"])
    return g.drop(columns="log1m").reset_index()


def risk_profile(circuit_days, percentiles=(50, 75, 90, 95, 99, 99.9)):
    """
    What a circuit-day looks like at various risk percentiles.

    This is the table that answers "is 2% vs 33% real?" -- it shows the spread
    between a routine day and an extreme fire-weather day.
    """
    p = circuit_days["p_any"].to_numpy()
    rows = [{"percentile": q, "p_any": float(np.percentile(p, q))}
            for q in percentiles]
    rows.append({"percentile": "max", "p_any": float(p.max())})
    rows.append({"percentile": "mean", "p_any": float(p.mean())})
    return pd.DataFrame(rows)


def compare_raw_vs_calibrated(df_raw, df_cal, label_col="y"):
    """
    The point of the whole project, in one table.

    Pass the same circuit-day frame twice, once with uncorrected probabilities
    and once with corrected ones, and show what each implies for a routine day
    versus an extreme day.
    """
    out = []
    for name, d in (("uncorrected", df_raw), ("calibrated", df_cal)):
        cd = aggregate_to_circuit_days(d, label_col=label_col)
        p = cd["p_any"].to_numpy()
        out.append({
            "probabilities": name,
            "median day": float(np.median(p)),
            "p95 day": float(np.percentile(p, 95)),
            "p99.9 day": float(np.percentile(p, 99.9)),
            "days/yr over 20%": float((p > 0.20).mean() * 365.25),
        })
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

def threshold_table(circuit_days, thresholds=(0.02, 0.05, 0.10, 0.20, 0.33, 0.50)):
    """
    For each candidate de-energization threshold:

      shutoffs_per_circuit_yr  how often a circuit would be cut
      pct_ignitions_covered    share of actual ignitions that happened on a
                               day the threshold would have flagged
      false_shutoff_rate       share of flagged days with no ignition
      implied_cost_ratio       the break-even ratio of (fire cost) to
                               (shutoff cost) that justifies this threshold

    The last column is the one that makes this a decision, not a metric. A
    threshold t is rational when the cost of a fire exceeds the cost of a
    shutoff by at least (1-t)/t. At t = 0.33 you are implicitly saying a fire
    is at least ~2x as costly as a shutoff; at t = 0.02, ~49x. Stating the
    implied ratio lets a regulator argue about the cost assumption rather than
    the arithmetic.
    """
    if "y_any" not in circuit_days.columns:
        raise ValueError("need y_any labels to score coverage")

    p = circuit_days["p_any"].to_numpy()
    y = circuit_days["y_any"].to_numpy().astype(bool)
    n_circ = circuit_days["circuit_id"].nunique()
    n_days = circuit_days["date"].nunique()
    years = n_days / 365.25

    rows = []
    for t in thresholds:
        flag = p >= t
        n_flag = int(flag.sum())
        rows.append({
            "threshold": t,
            "shutoffs_per_circuit_yr": n_flag / max(n_circ, 1) / max(years, 1e-9),
            "pct_ignitions_covered": float(y[flag].sum() / max(y.sum(), 1) * 100),
            "false_shutoff_rate": float((~y[flag]).sum() / max(n_flag, 1) * 100)
                                   if n_flag else float("nan"),
            "implied_cost_ratio": (1 - t) / t,
        })
    return pd.DataFrame(rows)


def plot_threshold_tradeoff(circuit_days, out_path="outputs/threshold.png"):
    """Shutoff burden against ignition coverage, as the threshold sweeps."""
    import matplotlib.pyplot as plt

    ts = np.linspace(0.005, 0.6, 120)
    p = circuit_days["p_any"].to_numpy()
    y = circuit_days["y_any"].to_numpy().astype(bool)
    n_circ = circuit_days["circuit_id"].nunique()
    years = circuit_days["date"].nunique() / 365.25

    burden, cover = [], []
    for t in ts:
        f = p >= t
        burden.append(f.sum() / n_circ / years)
        cover.append(y[f].sum() / max(y.sum(), 1) * 100)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(burden, cover, lw=2)

    for t in (0.05, 0.20, 0.33):
        f = p >= t
        bx = f.sum() / n_circ / years
        cy = y[f].sum() / max(y.sum(), 1) * 100
        ax.plot(bx, cy, "o", ms=7, color="crimson")
        ax.annotate(f"  p≥{t:.0%}", (bx, cy), fontsize=9, va="center")

    ax.set_xlabel("shutoff-days per circuit per year")
    ax.set_ylabel("% of actual ignitions on a flagged day")
    ax.set_title("De-energization threshold trade-off", fontsize=12)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
