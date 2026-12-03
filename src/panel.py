"""
Build the cell-day panel: the grid, the ignition labels, and the
downsampled training set.

Design choice worth defending in the writeup:
  - TRAIN on downsampled negatives (tractable)
  - EVALUATE on the complete un-downsampled panel for held-out years
Evaluating un-downsampled means Brier score and the reliability diagram are
computed at the true base rate with no evaluation-side fudging. The prior
correction exists only to make the model's outputs mean what they say.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Default bounding box. The real pipeline uses src.islands.ISLANDS["oahu"];
# this Maui box is kept only as the synthetic generator's default so the
# offline demo stays reproducible.
MAUI_BBOX = dict(lon_min=-156.75, lon_max=-155.95, lat_min=20.55, lat_max=21.05)

GRID_KM = 1.0
KM_PER_DEG_LAT = 110.574


@dataclass
class PanelSpec:
    year_start: int = 2003
    year_end: int = 2023
    neg_per_pos: int = 100
    seed: int = 17


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

def build_grid(bbox=MAUI_BBOX, grid_km=GRID_KM):
    """
    Regular lat/lon grid over the bounding box, spaced ~grid_km.

    Returns a DataFrame with cell_id, lon, lat (cell centroids).

    NOTE: you must apply a land mask before using this. Two-thirds of the box
    is ocean, and leaving ocean cells in silently deflates your base rate.
    Easiest mask: a Maui coastline polygon from the Hawaii Statewide GIS
    portal, via geopandas.sjoin. Do not skip this step.
    """
    mid_lat = (bbox["lat_min"] + bbox["lat_max"]) / 2
    dlat = grid_km / KM_PER_DEG_LAT
    dlon = grid_km / (KM_PER_DEG_LAT * np.cos(np.deg2rad(mid_lat)))

    lats = np.arange(bbox["lat_min"], bbox["lat_max"], dlat)
    lons = np.arange(bbox["lon_min"], bbox["lon_max"], dlon)

    lon_g, lat_g = np.meshgrid(lons, lats)
    grid = pd.DataFrame({"lon": lon_g.ravel(), "lat": lat_g.ravel()})
    grid.insert(0, "cell_id", np.arange(len(grid)))
    return grid


def assign_cells(points, grid, bbox=MAUI_BBOX, grid_km=GRID_KM):
    """
    Snap ignition points to grid cells by integer binning (fast, no spatial
    join needed since the grid is regular).

    points: DataFrame with 'lon', 'lat'
    Returns the input with a 'cell_id' column; points outside the grid get -1.
    """
    mid_lat = (bbox["lat_min"] + bbox["lat_max"]) / 2
    dlat = grid_km / KM_PER_DEG_LAT
    dlon = grid_km / (KM_PER_DEG_LAT * np.cos(np.deg2rad(mid_lat)))

    n_lon = len(np.arange(bbox["lon_min"], bbox["lon_max"], dlon))

    i = np.floor((points["lat"] - bbox["lat_min"]) / dlat).astype(int)
    j = np.floor((points["lon"] - bbox["lon_min"]) / dlon).astype(int)

    n_lat = len(np.arange(bbox["lat_min"], bbox["lat_max"], dlat))
    valid = (i >= 0) & (i < n_lat) & (j >= 0) & (j < n_lon)

    out = points.copy()
    out["cell_id"] = np.where(valid, i * n_lon + j, -1)
    return out


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def load_fpa_fod_maui(sqlite_path, spec=PanelSpec()):
    """DEPRECATED for real data -- use src.islands.load_fires(), which
    handles the Julian DISCOVERY_DATE encoding and per-island boxes.
    Retained because the synthetic database uses date strings."""
    """
    Pull Maui ignitions out of the FPA-FOD SQLite/SpatiaLite file.

    Download: https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.7
    (7th edition, 1992-2024). Column names have shifted between editions --
    print the schema before trusting this query.

    Profile the result before modelling. Specifically check:
      - what share of records have real coordinates vs. snapped centroids
      - how counts per year change (reporting completeness is NOT constant)
      - the NWCG cause distribution
    That profiling IS the "data improvements" deliverable; write it down.
    """
    import sqlite3

    con = sqlite3.connect(sqlite_path)
    q = """
        SELECT FOD_ID, FIRE_YEAR, DISCOVERY_DOY, DISCOVERY_DATE,
               LATITUDE AS lat, LONGITUDE AS lon,
               FIRE_SIZE, NWCG_GENERAL_CAUSE, FIPS_NAME, STATE
        FROM Fires
        WHERE STATE = 'HI' AND FIRE_YEAR BETWEEN ? AND ?
    """
    df = pd.read_sql_query(q, con, params=(spec.year_start, spec.year_end))
    con.close()

    # Maui County includes Molokai and Lanai -- filter by the bbox instead so
    # you get Maui island only.
    b = MAUI_BBOX
    m = (df.lon.between(b["lon_min"], b["lon_max"]) &
         df.lat.between(b["lat_min"], b["lat_max"]))
    return df.loc[m].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Panel + sampling
# ---------------------------------------------------------------------------

def build_full_panel(grid, spec=PanelSpec()):
    """
    Complete cell-day skeleton. For masked Maui at 1 km this is roughly
    1,900 cells x 7,670 days = ~15M rows. Fine in DuckDB/Polars; use pandas
    only if you have the RAM.
    """
    days = pd.date_range(f"{spec.year_start}-01-01", f"{spec.year_end}-12-31", freq="D")
    panel = pd.MultiIndex.from_product(
        [grid.cell_id.values, days], names=["cell_id", "date"]
    ).to_frame(index=False)
    return panel


def label_panel(panel, fires):
    """
    Mark cell-days with >=1 ignition as y=1.

    Note the >=1: two fires in the same cell on the same day is still one
    positive. We are modelling "does an ignition occur here today", not how
    many -- which keeps the target a clean Bernoulli.
    """
    # Prefer an already-parsed 'date' column. In the REAL FPA-FOD database
    # DISCOVERY_DATE is a Julian day number, so re-parsing it here as a
    # datetime silently yields 1970-era garbage and nothing ever matches --
    # which presents as "0 positives" rather than as an error.
    # src.islands.load_fires does the Julian conversion and checks it.
    f = fires.loc[fires.cell_id >= 0].copy()
    if "date" in f.columns:
        f["date"] = pd.to_datetime(f["date"]).dt.normalize()
    else:
        f["date"] = pd.to_datetime(f["DISCOVERY_DATE"]).dt.normalize()
    f = f[["cell_id", "date"]].drop_duplicates()
    f["y"] = 1

    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    # Align datetime resolution; a us/ns mismatch makes the merge silently
    # match nothing.
    f["date"] = f["date"].astype(panel["date"].dtype)

    panel = panel.merge(f, on=["cell_id", "date"], how="left")
    panel["y"] = panel["y"].fillna(0).astype("int8")

    matched = int(panel["y"].sum())
    if len(f) and matched == 0:
        raise ValueError(
            f"Labelling matched 0 of {len(f):,} fire cell-days. Check that the "
            f"fire dates and panel dates are the same type and in range "
            f"(fires {f.date.min()} to {f.date.max()}, "
            f"panel {panel.date.min()} to {panel.date.max()})."
        )
    return panel


def downsample_negatives(panel, spec=PanelSpec()):
    """
    Keep every positive, sample negatives at neg_per_pos:1.

    Returns (sample_df, sampling_info). sampling_info carries the counts the
    prior correction needs -- do not lose it, and do not recompute the ratio
    from the sample later.
    """
    rng = np.random.default_rng(spec.seed)

    pos = panel.index[panel.y == 1].to_numpy()
    neg = panel.index[panel.y == 0].to_numpy()

    n_keep = min(len(pos) * spec.neg_per_pos, len(neg))
    keep = rng.choice(neg, size=n_keep, replace=False)

    sample = panel.loc[np.concatenate([pos, keep])].sample(
        frac=1.0, random_state=spec.seed
    ).reset_index(drop=True)

    info = {
        "n_pos": int(len(pos)),
        "n_neg_total": int(len(neg)),
        "n_neg_kept": int(n_keep),
        "true_base_rate": float(len(pos) / len(panel)),
    }
    return sample, info


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def add_dryness_features(df, precip_col="prcp"):
    """
    Antecedent dryness, per cell. These matter far more than same-day weather:
    fuel state is a slow variable.

    Expects df sorted by (cell_id, date) with a daily precipitation column.
    """
    df = df.sort_values(["cell_id", "date"]).copy()
    g = df.groupby("cell_id", sort=False)[precip_col]

    for w in (30, 60, 90):
        df[f"precip_{w}d"] = g.transform(lambda s: s.rolling(w, min_periods=1).sum())

    dry = (df[precip_col] < 0.25).astype(int)
    df["days_since_rain"] = (
        dry.groupby(df.cell_id, sort=False)
        .transform(lambda s: s.groupby((s == 0).cumsum()).cumsum())
    )
    return df


def add_vpd(df, tmax_col="tmax", vp_col="vp"):
    """
    Vapour pressure deficit from Daymet tmax (C) and vapour pressure (Pa).
    VPD is a better fire predictor than raw temperature and Daymet gives you
    both ingredients for free.
    """
    svp = 610.7 * np.exp(17.38 * df[tmax_col] / (239.0 + df[tmax_col]))  # Pa
    df = df.copy()
    df["vpd"] = (svp - df[vp_col]).clip(lower=0)
    return df


# ---------------------------------------------------------------------------
# Spatial climatology
# ---------------------------------------------------------------------------

def add_spatial_climatology(panel, fires, cells, train_years,
                            strength=5.0, n_neighbours=8):
    """
    Per-cell historical ignition rate, learned from TRAINING YEARS ONLY.

    Why this is necessary
    ---------------------
    Oahu's ignitions are overwhelmingly human-caused and overwhelmingly
    spatial: 64% of cells never burn, while the top 5% carry 57% of all
    ignitions. Weather alone cannot express that. Worse, the weather here is
    9 km reanalysis, so every one of the ~76 cells inside a weather box shares
    an identical series -- the model is structurally unable to tell a roadside
    hotspot from the ridge next to it.

    This feature supplies the missing axis: where do ignitions actually happen.

    Why it is not leakage
    ---------------------
    Counts come only from `train_years`. Calibration and test years contribute
    nothing. This is the same information an operator has on day one -- a map
    of where fires have historically started -- not information from the future.

    Smoothing
    ---------
    A cell with zero recorded fires is not a cell with zero risk, so raw counts
    would hand out absolute zeros. An empirical-Bayes shrink pulls each cell
    toward the island-wide rate in proportion to how little evidence it has:

        rate = (count + strength * prior) / (days + strength)

    A neighbourhood average over the nearest cells is added as a second
    feature, so a quiet cell beside a busy one still inherits some risk.
    """
    from scipy.spatial import cKDTree

    f = fires.loc[fires.cell_id >= 0].copy()
    if "date" in f.columns:
        f["date"] = pd.to_datetime(f["date"])
    else:
        f["date"] = pd.to_datetime(f["DISCOVERY_DATE"])

    tr = f[f["date"].dt.year.isin(list(train_years))]
    n_days = tr["date"].dt.normalize().nunique() or 1

    counts = (tr.groupby("cell_id").size()
              .reindex(cells.cell_id.values, fill_value=0).astype(float))
    prior = counts.sum() / (len(cells) * n_days)          # island-wide rate

    rate = (counts + strength * prior * n_days) / (n_days + strength * n_days)

    # Neighbourhood mean, which lets quiet cells borrow from busy neighbours
    xy = np.column_stack([
        cells.lon.values * np.cos(np.deg2rad(cells.lat.values.mean())),
        cells.lat.values,
    ])
    tree = cKDTree(xy)
    _, idx = tree.query(xy, k=min(n_neighbours + 1, len(cells)))
    nbr = rate.values[idx].mean(axis=1)

    clim = pd.DataFrame({
        "cell_id": cells.cell_id.values,
        "cell_rate_log": np.log(rate.values + 1e-9),
        "nbr_rate_log": np.log(nbr + 1e-9),
    })

    out = panel.merge(clim, on="cell_id", how="left")
    out["cell_rate_log"] = out["cell_rate_log"].astype("float32")
    out["nbr_rate_log"] = out["nbr_rate_log"].astype("float32")
    return out
