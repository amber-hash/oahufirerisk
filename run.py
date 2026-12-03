"""
End-to-end pipeline.

    python run.py --source synthetic     # works right now, no downloads
    python run.py --source real          # after you fetch FPA-FOD + Daymet

Everything between loading and scoring is identical for both sources. That is
the point of the synthetic path: prove the logic, then swap the inputs.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.panel import (
    PanelSpec, add_dryness_features, add_spatial_climatology, add_vpd,
    assign_cells,
    downsample_negatives, label_panel, load_fpa_fod_maui,
)
from src.model import headline_figure, run_experiment
from src.circuit import (
    aggregate_to_circuit_days, assign_circuits, circuit_sizes,
    compare_raw_vs_calibrated, plot_threshold_tradeoff, risk_profile,
    threshold_table,
)

# Synthetic data spans 2003-2023. The REAL data cannot: Hawaii's reporting to
# FPA-FOD collapses after 2020 (924 records in 2020, 17 in 2021), so 2021-2024
# is not a quiet period, it is a reporting gap, and what little survives is
# biased toward large fires. See outputs/fpa_fod_profile.txt.
SPLITS = {
    "synthetic": dict(train=range(2003, 2017), calib=[2017, 2018, 2019],
                      test=[2020, 2021, 2022, 2023]),
    "real":      dict(train=range(2003, 2015), calib=[2015, 2016],
                      test=[2017, 2018, 2019, 2020]),
}

# Must match the spacing the cells were built at, or fires bin into the wrong
# cells and silently vanish. The synthetic generator uses 2 km for speed; the
# real pipeline uses 1 km.
GRID_KM = {"synthetic": 2.0, "real": 1.0}

# The bounding box used to BIN fires must be the same one used to BUILD the
# grid, or cell_ids do not line up and every fire lands outside. The
# synthetic generator uses the Maui box; the real path uses Oahu.
ISLAND = "oahu"

OUT = Path("outputs")


# ---------------------------------------------------------------------------
# Loaders -- the ONLY part that differs between synthetic and real
# ---------------------------------------------------------------------------

def load_synthetic():
    d = Path("data/synthetic")
    if not (d / "weather.parquet").exists():
        raise SystemExit("Run `python -m src.synthetic` first.")
    cells = pd.read_parquet(d / "cells.parquet")
    weather = pd.read_parquet(d / "weather.parquet")
    fires = load_fpa_fod_maui(d / "fpa_fod_fake.sqlite")
    return cells, weather, fires


def load_real(island="oahu"):
    """
    Real Oahu data: FPA-FOD ignitions + Open-Meteo daily weather.

    Expects, in data/raw/:
      Data/FPA_FOD_*.sqlite        the federal fire database
      cells_<island>.parquet       land-masked grid (fetch_weather.py)
      weather_<island>.parquet     daily weather per weather point (same)

    Run `python fetch_weather.py` on a machine with internet first.
    """
    from src.islands import load_fires

    raw = Path("data/raw")
    db = sorted(raw.glob("**/FPA_FOD_*.sqlite"))
    if not db:
        raise SystemExit("No FPA_FOD_*.sqlite under data/raw/ -- see REAL_DATA.md")

    cells_p = raw / f"cells_{island}.parquet"
    wx_p = raw / f"weather_{island}.parquet"
    if not (cells_p.exists() and wx_p.exists()):
        raise SystemExit(
            f"Missing {cells_p.name} / {wx_p.name}.\n"
            f"Run `python fetch_weather.py` on a machine with internet."
        )

    cells = pd.read_parquet(cells_p)
    wx = pd.read_parquet(wx_p)

    # Return weather at POINT level, NOT expanded to cells.
    #
    # Every cell inside one ERA5-Land box shares an identical weather series,
    # so there are only 25 distinct series behind 1,895 cells. Expanding first
    # would mean computing the same rolling windows 76x over and carrying a
    # 12.5M-row float table through feature engineering. Features are computed
    # on the 25 series (164k rows) and broadcast afterwards.
    wx = wx.rename(columns={"date": "date"})
    wx["date"] = pd.to_datetime(wx["date"]).dt.normalize()

    if "elevation" in wx.columns:
        elev = wx.groupby("point_id")["elevation"].first()
        cells = cells.merge(elev.rename("elevation"), on="point_id", how="left")
    weather = wx

    fires = load_fires(db[0], island=island, year_start=2003, year_end=2020)
    return cells, weather, fires


# ---------------------------------------------------------------------------

def main(source="synthetic"):
    OUT.mkdir(exist_ok=True)
    spec = PanelSpec(year_start=min(SPLITS[source]["train"]),
                     year_end=max(SPLITS[source]["test"]), neg_per_pos=100)

    print(f"[1/6] loading ({source}) ...")
    sp = SPLITS[source]
    train_years = list(sp["train"]); calib_years = list(sp["calib"])
    test_years = list(sp["test"])
    cells, weather, fires = load_synthetic() if source == "synthetic" else load_real()
    print(f"      {len(cells):,} land cells | {len(weather):,} cell-days "
          f"| {len(fires):,} fire records")

    print("[2/6] binning fires to grid ...")
    from src.panel import MAUI_BBOX
    from src.islands import ISLANDS
    bbox = MAUI_BBOX if source == "synthetic" else ISLANDS[ISLAND]
    fires = assign_cells(fires, cells, bbox=bbox, grid_km=GRID_KM[source])
    land = set(cells.cell_id)
    lost = int((fires.cell_id < 0).sum())
    unmatched = int((~fires.cell_id.isin(land)).sum())
    print(f"      outside grid: {lost} | not on a land cell: {unmatched}")
    if unmatched > 0.2 * len(fires):
        print("      WARNING: >20% of fires did not land on a cell. "
              "Check that GRID_KM matches how the grid was built.")

    print("[3/6] features ...")
    if source == "synthetic":
        panel = add_vpd(add_dryness_features(weather))
        panel = panel.merge(cells[["cell_id", "elevation"]],
                            on="cell_id", how="left")
    else:
        # Rolling windows on 25 weather series, not 1,895 copies of them.
        wx = add_dryness_features(weather.rename(columns={"point_id": "cell_id"}))
        wx = wx.rename(columns={"cell_id": "point_id"})
        feat_cols = [c for c in wx.columns if c not in ("point_id", "date",
                                                        "elevation")]
        print(f"      {len(wx):,} weather rows -> broadcasting to "
              f"{len(cells):,} cells")
        dates = wx["date"].drop_duplicates().sort_values()
        panel = pd.MultiIndex.from_product(
            [cells.cell_id.values, dates.values], names=["cell_id", "date"]
        ).to_frame(index=False)
        panel = panel.merge(cells[["cell_id", "point_id", "elevation"]],
                            on="cell_id", how="left")
        panel = panel.merge(wx[["point_id", "date"] + feat_cols],
                            on=["point_id", "date"], how="left")
        for c in feat_cols:
            panel[c] = panel[c].astype("float32")

    # Where ignitions historically happen, learned from TRAIN YEARS ONLY.
    # Without this the model has no spatial axis at all: inside one 9 km
    # weather box every cell shares an identical series, so a roadside
    # hotspot and the ridge beside it look the same.
    panel = add_spatial_climatology(panel, fires, cells, train_years)

    print("[4/6] labelling ...")
    panel = label_panel(panel, fires)
    year = pd.to_datetime(panel["date"]).dt.year
    print(f"      positives: {int(panel.y.sum()):,} "
          f"| base rate: {panel.y.mean():.3e}")

    # Downsample ONLY the training years. Calibration and test stay complete,
    # so every reported score is computed at the true base rate.
    print("[5/6] sampling + fitting ...")
    train_panel = panel[year.isin(train_years)]
    sample, info = downsample_negatives(train_panel, spec)
    print(f"      train rows: {len(train_panel):,} -> {len(sample):,}"
          f"  (kept {info['n_neg_kept']:,} of {info['n_neg_total']:,} negatives)")

    full_eval = panel[year.isin(calib_years + test_years)]

    results, preds = run_experiment(
        sample, full_eval, info, train_years, calib_years, test_years
    )

    print("[6/6] scoring ...")
    test = full_eval[pd.to_datetime(full_eval["date"]).dt.year.isin(test_years)]
    y_test = test["y"].to_numpy()

    # If ground truth exists (synthetic only), score the ORACLE -- the true
    # generating probabilities. This is the single most clarifying number in
    # the project: Brier Skill Score looks tiny at a 5e-4 base rate no matter
    # how good the model is, so the meaningful question is not "is BSS high"
    # but "what fraction of the ACHIEVABLE skill did we capture".
    gt_path = Path("data/synthetic/ground_truth.parquet")
    if source == "synthetic" and gt_path.exists():
        from src.calibration import brier_skill_score
        gt = pd.read_parquet(gt_path)
        gt["date"] = pd.to_datetime(gt["date"]).dt.normalize()
        merged = test[["cell_id", "date", "y"]].merge(gt, on=["cell_id", "date"])
        oracle_bss = brier_skill_score(merged.y, merged.p_true)
        best = results.loc[results.model != "climatology", "bss"].max()
        results["pct_of_achievable"] = (results.bss / oracle_bss * 100).round(1)
        print(f"      oracle BSS = {oracle_bss:.5f}  "
              f"| best model captures {best / oracle_bss * 100:.0f}% of it")

    results.to_csv(OUT / "results.csv", index=False)
    auc_val = float(results.loc[results.model == "gbm + prior", "auc"].iloc[0]) \
        if "auc" in results.columns else None
    fig = headline_figure(y_test, preds, out_path=OUT / "reliability.png",
                          auc=auc_val)

    pd.set_option("display.width", 120)
    print()
    print(results.to_string(index=False, float_format=lambda v: f"{v:.6g}"))

    # ---------------------------------------------------------------
    # Decision layer: aggregate to circuit-days and derive a threshold
    # ---------------------------------------------------------------
    print("\n[7/7] circuit-level risk ...")
    circ = circuit_report(test, cells, preds, results, OUT)

    print(f"\nwrote {OUT/'results.csv'}, {fig},")
    print(f"      {OUT/'circuit_thresholds.csv'}, {OUT/'threshold.png'}")

    resume_numbers(results, circ, panel, info, source)
    return results, preds, y_test


def circuit_report(test, cells, preds, results, out):
    """Aggregate cell-day probabilities to circuit-days and sweep thresholds."""
    cells_c = assign_circuits(cells)
    sizes = circuit_sizes(cells_c)
    print(f"      {len(sizes)} circuits | {sizes.min()}-{sizes.max()} cells each "
          f"(median {int(sizes.median())})")

    base = test[["cell_id", "date", "y"]].merge(
        cells_c[["cell_id", "circuit_id"]], on="cell_id", how="left"
    )

    best_name = "gbm + prior"
    cal = base.assign(p=preds[best_name])
    raw = base.assign(p=preds["gbm raw"])

    cmp_tbl = compare_raw_vs_calibrated(raw, cal)
    print("\n  Why calibration matters at the decision layer:")
    print(cmp_tbl.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    cd = aggregate_to_circuit_days(cal)
    prof = risk_profile(cd)
    print("\n  Circuit-day risk profile (calibrated):")
    print(prof.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    thr = threshold_table(cd)
    print("\n  De-energization thresholds:")
    print(thr.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    thr.to_csv(out / "circuit_thresholds.csv", index=False)
    cmp_tbl.to_csv(out / "circuit_raw_vs_calibrated.csv", index=False)
    plot_threshold_tradeoff(cd, out_path=out / "threshold.png")

    return {"profile": prof, "thresholds": thr, "compare": cmp_tbl,
            "circuit_days": cd}


def resume_numbers(results, circ, panel, info, source='real'):
    """Every figure the resume bullets need, printed in one block."""
    g = results[results.model == "gbm raw"].iloc[0]
    best = results[results.model == "gbm + prior"].iloc[0]
    prof = circ["profile"].set_index("percentile")["p_any"]
    cmp_ = circ["compare"].set_index("probabilities")

    print("\n" + "=" * 62)
    print("RESUME NUMBERS".center(62))
    print("=" * 62)
    print(f"  cell-days in panel            {len(panel):>14,}")
    print(f"  ignition records              {int(panel.y.sum()):>14,}")
    print(f"  base rate                     {panel.y.mean():>14.2e}")
    print(f"  negatives kept for training   {info['n_neg_kept']:>14,}"
          f"  of {info['n_neg_total']:,}")
    print()
    print(f"  prediction inflation          {g.mean_pred / g.base_rate:>13.0f}x")
    print(f"  uncorrected Brier skill       {g.bss:>14.2f}")
    print(f"  corrected Brier skill         {best.bss:>14.4f}")
    print(f"  calibration error cut         {g.ece / best.ece:>13.0f}x"
          f"   ({g.ece:.1e} -> {best.ece:.1e})")
    if "pct_of_achievable" in results.columns:
        print(f"  % of achievable skill         {best.pct_of_achievable:>13.0f}%")
    print()
    if "auc" in results.columns:
        print(f"  AUC (identical before/after)  {best.auc:>14.3f}")
        print(f"  lift, top 1% of cell-days     {best.lift_top1pct:>13.1f}x")
        print(f"  PR-AUC vs base rate           "
              f"{best.pr_auc / best.base_rate:>13.1f}x")
        print()
    print(f"  circuit-day risk, median      {prof[50]:>14.1%}")
    print(f"  circuit-day risk, p99.9       {prof[99.9]:>14.1%}")
    print(f"  uncorrected would flag        "
          f"{cmp_.loc['uncorrected', 'days/yr over 20%']:>13.0f} days/yr over 20%")
    print(f"  calibrated flags              "
          f"{cmp_.loc['calibrated', 'days/yr over 20%']:>13.1f} days/yr over 20%")
    print("=" * 62)
    if source == "synthetic":
        print("  NOTE: SYNTHETIC data. Every figure changes with real FPA-FOD.")
    else:
        print("  Real FPA-FOD + Open-Meteo. Oahu, 2003-2020.")
    print("=" * 62)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "real"], default="synthetic")
    main(**vars(ap.parse_args()))
