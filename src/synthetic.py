"""
Generate fake data that matches the REAL schemas, so the whole pipeline can be
built and tested before downloading anything.

Two outputs:
  data/synthetic/fpa_fod_fake.sqlite   - same table/columns as FPA-FOD
  data/synthetic/weather.parquet       - same columns as a Daymet extraction

Because this generator knows the TRUE ignition probability it used, we can
check that the pipeline recovers it. That is a much stronger test than
"the code ran without crashing."

When you swap in real data, nothing downstream changes.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

# Coarser than real Maui (which is ~1,900 cells at 1 km) so this runs fast.
N_CELLS = 300
YEAR_START, YEAR_END = 2003, 2023
TARGET_BASE_RATE = 5e-4
SEED = 7

# Roughly Maui's footprint; only used to make plausible lat/lon values.
LON_MIN, LON_MAX = -156.70, -156.00
LAT_MIN, LAT_MAX = 20.57, 21.03


GRID_KM = 2.0   # real project uses 1.0; 2 km keeps the demo fast


def make_cells(rng):
    """
    Synthetic land cells on the SAME regular grid the real pipeline uses.

    This matters: by building on src.panel.build_grid and then keeping a random
    subset as "land", the synthetic path exercises the identical grid and
    point-binning code the real data will go through. A generator that invented
    its own cell scheme would test nothing.

    Real Maui has a strong leeward/windward split: the west and south are dry,
    the east (Hana side) is among the wettest places on earth. We encode that
    as a west-to-east aridity gradient so there is real spatial structure to
    find.
    """
    from src.panel import MAUI_BBOX, build_grid

    full = build_grid(MAUI_BBOX, grid_km=GRID_KM)

    # Stand-in for a coastline mask. In the real pipeline this is a spatial
    # join against a Maui polygon; here we just keep a random subset, since
    # most of the bounding box is ocean either way.
    keep = rng.choice(len(full), size=min(N_CELLS, len(full)), replace=False)
    cells = full.iloc[np.sort(keep)].reset_index(drop=True)

    b = MAUI_BBOX
    cells["aridity"] = 1.0 - (cells.lon - b["lon_min"]) / (b["lon_max"] - b["lon_min"])
    cells["elevation"] = rng.gamma(2.0, 350.0, len(cells)).clip(0, 3000)
    return cells


def make_weather(cells, rng):
    """
    Daily weather per cell with the same column names a Daymet extraction gives:
    prcp (mm), tmax/tmin (C), vp (Pa), srad (W/m2).

    Hawaii's dry season is roughly May-September, which is also its fire season.
    """
    days = pd.date_range(f"{YEAR_START}-01-01", f"{YEAR_END}-12-31", freq="D")
    doy = days.day_of_year.to_numpy()

    # +1 in the dry season (peaks ~day 200, late July), -1 in the wet season
    dry_season = -np.cos(2 * np.pi * (doy - 200) / 365.25)

    n_days, n_cells = len(days), len(cells)
    arid = cells.aridity.to_numpy()[None, :]
    elev = cells.elevation.to_numpy()[None, :]
    season = dry_season[:, None]

    # Rain: wetter cells rain more often, dry season suppresses it
    p_rain = np.clip(0.55 * (1 - arid) + 0.10 - 0.18 * season, 0.02, 0.95)
    wet = rng.random((n_days, n_cells)) < p_rain
    prcp = np.where(wet, rng.exponential(7.0, (n_days, n_cells)), 0.0)

    # Temperature: seasonal swing, cooler with elevation (~6.5 C per 1000 m)
    tmax = (28.0 + 3.0 * season - 6.5 * elev / 1000.0
            + rng.normal(0, 1.4, (n_days, n_cells)))
    tmin = tmax - rng.uniform(5, 9, (n_days, n_cells))

    # Vapour pressure: lower over arid cells -> higher VPD there
    svp = 610.7 * np.exp(17.38 * tmax / (239.0 + tmax))
    rh = np.clip(0.80 - 0.30 * arid - 0.08 * season
                 + rng.normal(0, 0.05, (n_days, n_cells)), 0.15, 0.98)
    vp = svp * rh

    srad = 280.0 + 60.0 * season + rng.normal(0, 25, (n_days, n_cells))

    df = pd.DataFrame({
        "cell_id": np.tile(cells.cell_id.to_numpy(), n_days),
        "date": np.repeat(days.to_numpy(), n_cells),
        "prcp": prcp.ravel().astype("float32"),
        "tmax": tmax.ravel().astype("float32"),
        "tmin": tmin.ravel().astype("float32"),
        "vp": vp.ravel().astype("float32"),
        "srad": srad.ravel().astype("float32"),
    })
    return df.sort_values(["cell_id", "date"]).reset_index(drop=True)


def true_ignition_probability(feat, cells):
    """
    The 'physics' the model is supposed to rediscover.

    Drivers, all of which are real: dry antecedent conditions, high vapour
    pressure deficit, arid leeward location, dry season. The intercept is then
    solved for so the overall base rate lands on TARGET_BASE_RATE.
    """
    arid = cells.set_index("cell_id").aridity.reindex(feat.cell_id).to_numpy()
    doy = pd.to_datetime(feat["date"]).dt.day_of_year.to_numpy()
    season = -np.cos(2 * np.pi * (doy - 200) / 365.25)

    # standardise so coefficients are interpretable
    z = lambda a: (a - np.nanmean(a)) / (np.nanstd(a) + 1e-9)

    lp = (1.10 * z(-feat["precip_90d"].to_numpy())     # drier 90 days -> riskier
          + 0.85 * z(feat["vpd"].to_numpy())           # thirstier air -> riskier
          + 0.70 * z(arid)                             # leeward -> riskier
          + 0.45 * z(season)                           # dry season -> riskier
          + 0.30 * z(np.log1p(feat["days_since_rain"].to_numpy())))

    # Irreducible noise: ignition is largely human-caused and genuinely
    # unpredictable from weather alone. This sets the ceiling on achievable
    # skill -- it is an arbitrary modelling choice here, not a fact about
    # Hawaii. Raise it to make the problem harder.
    rng = np.random.default_rng(SEED + 1)
    lp = lp + rng.normal(0, 0.6, len(lp))

    return lp


def generate(out_dir="data/synthetic"):
    rng = np.random.default_rng(SEED)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("building cells + weather ...")
    cells = make_cells(rng)
    weather = make_weather(cells, rng)

    # Features must exist before we can define the true probability
    from src.panel import add_dryness_features, add_vpd
    feat = add_vpd(add_dryness_features(weather))

    print("solving for ignition probability ...")
    lp = true_ignition_probability(feat, cells)

    # bisect the intercept so mean(p) == TARGET_BASE_RATE
    lo, hi = -25.0, 5.0
    for _ in range(80):
        mid = (lo + hi) / 2
        m = 1.0 / (1.0 + np.exp(-(lp + mid)))
        if m.mean() < TARGET_BASE_RATE:
            lo = mid
        else:
            hi = mid
    p_true = 1.0 / (1.0 + np.exp(-(lp + (lo + hi) / 2)))

    y = rng.random(len(p_true)) < p_true
    print(f"  base rate = {y.mean():.3e}   fires = {y.sum():,}")

    # --- write the fake FPA-FOD sqlite, real column names ---
    hit = feat.loc[y, ["cell_id", "date"]].merge(cells, on="cell_id")
    fires = pd.DataFrame({
        "FOD_ID": np.arange(1, len(hit) + 1),
        "FIRE_YEAR": pd.to_datetime(hit["date"]).dt.year.to_numpy(),
        "DISCOVERY_DATE": pd.to_datetime(hit["date"]).dt.strftime("%Y-%m-%d"),
        "DISCOVERY_DOY": pd.to_datetime(hit["date"]).dt.day_of_year.to_numpy(),
        # Jitter within the cell so assign_cells has to genuinely bin these
        # back, exactly as it will with real FPA-FOD coordinates.
        "LATITUDE": hit["lat"].to_numpy() + rng.uniform(0, GRID_KM / 110.574, len(hit)),
        "LONGITUDE": hit["lon"].to_numpy() + rng.uniform(
            0, GRID_KM / (110.574 * np.cos(np.deg2rad(20.8))), len(hit)),
        "FIRE_SIZE": rng.lognormal(1.0, 2.0, len(hit)).round(2),
        "NWCG_GENERAL_CAUSE": rng.choice(
            ["Debris and open burning", "Equipment and vehicle use", "Arson",
             "Natural", "Missing data/not specified"],
            len(hit), p=[0.34, 0.26, 0.17, 0.05, 0.18]),
        "STATE": "HI",
        "FIPS_NAME": "Maui",
    })

    db = out / "fpa_fod_fake.sqlite"
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    fires.to_sql("Fires", con, index=False)
    con.close()

    cells.to_parquet(out / "cells.parquet", index=False)
    weather.to_parquet(out / "weather.parquet", index=False)

    # Keep the ground truth so we can check the pipeline recovers it.
    pd.DataFrame({
        "cell_id": feat.cell_id.to_numpy(),
        "date": feat.date.to_numpy(),
        "p_true": p_true.astype("float32"),
    }).to_parquet(out / "ground_truth.parquet", index=False)

    print(f"wrote {db}")
    print(f"wrote {out/'weather.parquet'}  ({len(weather):,} cell-days)")
    return cells, weather, fires


if __name__ == "__main__":
    generate()
