"""
Island bounding boxes and the real FPA-FOD loader.

Two things here that the synthetic path did not need:

1. DISCOVERY_DATE in FPA-FOD is a JULIAN DAY NUMBER (e.g. 2448655.5), not a
   date string. Parsing it as a string silently produces garbage. We convert
   it properly and assert the result against FIRE_YEAR and DISCOVERY_DOY,
   which the file also carries -- a free consistency check on 2.66M rows.

2. County is not island. Maui County contains Molokai and Lanai; Honolulu
   County is Oahu plus the uninhabited Northwestern Hawaiian Islands chain,
   which stretches 1,500 km northwest and would blow up a bounding box. So we
   filter by explicit per-island boxes, not by FIPS_NAME.
"""

import sqlite3

import pandas as pd

# Per-island boxes (WGS84). Deliberately tight -- the point is to exclude
# neighbouring islands and open ocean, not to be generous.
ISLANDS = {
    "oahu":   dict(lon_min=-158.32, lon_max=-157.62, lat_min=21.23, lat_max=21.73),
    "maui":   dict(lon_min=-156.75, lon_max=-155.95, lat_min=20.55, lat_max=21.05),
    "hawaii": dict(lon_min=-156.10, lon_max=-154.75, lat_min=18.88, lat_max=20.30),
    "kauai":  dict(lon_min=-159.80, lon_max=-159.26, lat_min=21.84, lat_max=22.25),
}

# Approximate Oahu coastline, clockwise from Kaena Point (the west tip).
#
# This is a STAND-IN. The real pipeline should use a coastline polygon from
# the Hawaii Statewide GIS portal (geodata.hawaii.gov); this hand-drawn
# outline is accurate to roughly a kilometre and deliberately cuts across the
# mouths of Pearl Harbor and Kaneohe Bay rather than tracing into them. It
# exists so the land mask can be applied offline. Swap it and nothing else
# changes.
OAHU_COAST = [
    (-158.281, 21.574),   # Kaena Point
    (-158.195, 21.622),
    (-158.110, 21.638),
    (-158.035, 21.650),
    (-157.988, 21.706),   # Kahuku Point
    (-157.921, 21.675),
    (-157.860, 21.615),
    (-157.823, 21.555),
    (-157.790, 21.500),
    (-157.748, 21.455),
    (-157.705, 21.398),
    (-157.653, 21.325),   # Makapuu
    (-157.688, 21.267),   # Koko Head
    (-157.760, 21.258),
    (-157.822, 21.254),   # Diamond Head
    (-157.900, 21.272),
    (-157.975, 21.300),   # Pearl Harbor mouth
    (-158.058, 21.300),
    (-158.117, 21.291),   # Barbers Point
    (-158.145, 21.345),
    (-158.192, 21.425),
    (-158.235, 21.495),
    (-158.281, 21.574),
]


def land_mask(lon, lat, polygon=OAHU_COAST):
    """
    Point-in-polygon by ray casting. No geopandas needed.

    Returns a boolean array: True where the point is inside the coastline.
    Applying this matters enormously -- the Oahu bounding box is mostly ocean,
    and ocean cells left in the panel silently deflate the base rate.
    """
    import numpy as np

    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    px = np.array([p[0] for p in polygon])
    py = np.array([p[1] for p in polygon])

    inside = np.zeros(lon.shape, dtype=bool)
    n = len(polygon)
    j = n - 1
    for i in range(n):
        cond = ((py[i] > lat) != (py[j] > lat)) & (
            lon < (px[j] - px[i]) * (lat - py[i]) / (py[j] - py[i] + 1e-15) + px[i]
        )
        inside ^= cond
        j = i
    return inside


FIRE_COLUMNS = [
    "FOD_ID", "FIRE_YEAR", "DISCOVERY_DATE", "DISCOVERY_DOY",
    "LATITUDE", "LONGITUDE", "FIRE_SIZE", "FIRE_SIZE_CLASS",
    "NWCG_CAUSE_CLASSIFICATION", "NWCG_GENERAL_CAUSE",
    "SOURCE_SYSTEM_TYPE", "NWCG_REPORTING_AGENCY",
    "STATE", "FIPS_NAME",
]


def julian_to_datetime(series):
    """
    FPA-FOD stores DISCOVERY_DATE as a Julian Day Number. 2448655.5 is
    1992-02-03. pandas handles this with origin='julian'.
    """
    return pd.to_datetime(series, origin="julian", unit="D").dt.normalize()


def load_fires(sqlite_path, island="oahu", year_start=2003, year_end=2024,
               verify=True):
    """
    Load one island's ignition records from the real FPA-FOD database.

    Returns a DataFrame with a proper 'date' column plus 'lon'/'lat' aliases,
    so it drops straight into assign_cells().
    """
    if island not in ISLANDS:
        raise ValueError(f"island must be one of {list(ISLANDS)}")
    b = ISLANDS[island]

    con = sqlite3.connect(sqlite_path)
    q = f"""
        SELECT {', '.join(FIRE_COLUMNS)}
        FROM Fires
        WHERE STATE = 'HI'
          AND FIRE_YEAR BETWEEN ? AND ?
          AND LONGITUDE BETWEEN ? AND ?
          AND LATITUDE  BETWEEN ? AND ?
    """
    df = pd.read_sql_query(
        q, con,
        params=(year_start, year_end,
                b["lon_min"], b["lon_max"], b["lat_min"], b["lat_max"]),
    )
    con.close()

    df["date"] = julian_to_datetime(df["DISCOVERY_DATE"])
    df["lon"] = df["LONGITUDE"]
    df["lat"] = df["LATITUDE"]

    if verify and len(df):
        bad_year = (df["date"].dt.year != df["FIRE_YEAR"]).sum()
        bad_doy = (df["date"].dt.dayofyear != df["DISCOVERY_DOY"]).sum()
        if bad_year or bad_doy:
            raise ValueError(
                f"Julian date conversion disagrees with the file's own "
                f"FIRE_YEAR ({bad_year} rows) / DISCOVERY_DOY ({bad_doy} rows). "
                f"Do not proceed -- every label would be on the wrong day."
            )
    return df.reset_index(drop=True)


def coordinate_precision(fires):
    """
    How much of this data can be trusted at 1 km?

    Centroid-snapped records repeat an exact coordinate many times. They pile
    fires onto one cell, making it look catastrophic while the true locations
    look safe. Returns a summary plus the worst offenders.
    """
    n = len(fires)
    dup_mask = fires.duplicated(subset=["lat", "lon"], keep=False)
    top = (fires.groupby(["lat", "lon"]).size()
           .sort_values(ascending=False).head(10).rename("n_fires"))

    dec = fires["lat"].astype(str).str.split(".").str[-1].str.len()

    return {
        "n": n,
        "pct_sharing_coord": float(dup_mask.mean() * 100),
        "n_unique_coords": int(fires.groupby(["lat", "lon"]).ngroups),
        "max_fires_one_coord": int(top.iloc[0]) if len(top) else 0,
        "pct_in_top10_coords": float(top.sum() / n * 100) if n else 0.0,
        "decimal_places": dec.value_counts().sort_index().to_dict(),
        "worst": top,
    }
