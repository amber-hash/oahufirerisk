"""
SESSION 1 TOOL — inspect and profile the FPA-FOD fire database.

    python profile_fpa_fod.py data/raw/FPA_FOD_<date>.sqlite

Run it with no arguments to try it on the synthetic database first, so you can
see what the output looks like before wrestling with a 1 GB download.

It prints, in order:
  1. what tables and columns the file actually has     <- schema may differ
  2. how many Hawaii / Maui records there are
  3. fires per year                                    <- reporting changes!
  4. coordinate precision                              <- snapped vs real GPS
  5. cause breakdown                                   <- how much is missing
  6. possible duplicates

Everything it prints is material for your write-up. Save the output:

    python profile_fpa_fod.py <path> > outputs/fpa_fod_profile.txt
"""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MAUI = dict(lon_min=-156.75, lon_max=-155.95, lat_min=20.55, lat_max=21.05)

pd.set_option("display.width", 110)
pd.set_option("display.max_rows", 60)


def rule(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def show_schema(con):
    rule("1. WHAT IS ACTUALLY IN THIS FILE")

    tables = pd.read_sql_query(
        "SELECT name FROM sqlite_master WHERE type IN ('table','view')", con
    )
    print("Tables:", ", ".join(tables.name))

    # The fire table is usually 'Fires' but has been renamed between editions.
    candidates = [t for t in tables.name if "fire" in t.lower()]
    table = candidates[0] if candidates else tables.name[0]
    print(f"\nUsing table: {table}")

    cols = pd.read_sql_query(f"PRAGMA table_info({table})", con)
    print(f"\n{len(cols)} columns:")
    for i in range(0, len(cols), 4):
        print("   " + "  ".join(f"{c:<28}" for c in cols.name[i:i + 4]))
    return table, set(cols.name)


def pick(available, *names):
    """Return the first column name that exists, else None."""
    for n in names:
        if n in available:
            return n
    return None


def load_hawaii(con, table, cols):
    lat = pick(cols, "LATITUDE", "latitude")
    lon = pick(cols, "LONGITUDE", "longitude")
    state = pick(cols, "STATE", "state")
    year = pick(cols, "FIRE_YEAR", "fire_year")
    date = pick(cols, "DISCOVERY_DATE", "discovery_date")
    size = pick(cols, "FIRE_SIZE", "fire_size")
    cause = pick(cols, "NWCG_GENERAL_CAUSE", "NWCG_CAUSE_CLASSIFICATION",
                 "STAT_CAUSE_DESCR")
    county = pick(cols, "FIPS_NAME", "COUNTY")
    src = pick(cols, "SOURCE_SYSTEM", "SOURCE_SYSTEM_TYPE")

    want = [c for c in (year, date, lat, lon, size, cause, county, src, state) if c]
    q = f"SELECT {', '.join(want)} FROM {table}"
    if state:
        q += f" WHERE {state} = 'HI'"

    df = pd.read_sql_query(q, con)
    return df, dict(lat=lat, lon=lon, year=year, date=date,
                    size=size, cause=cause, county=county, src=src)


def main(path=None):
    if path is None:
        path = "data/synthetic/fpa_fod_fake.sqlite"
        print(">>> No path given — profiling the SYNTHETIC database.")
        print(">>> Pass the real file to profile it for real.\n")

    path = Path(path)
    if not path.exists():
        sys.exit(f"Not found: {path}\nSee REAL_DATA.md for the download.")

    print(f"File: {path}  ({path.stat().st_size / 1e6:,.0f} MB)")
    con = sqlite3.connect(path)
    table, cols = show_schema(con)
    df, c = load_hawaii(con, table, cols)
    con.close()

    rule("2. HOW MANY RECORDS")
    print(f"Hawaii records: {len(df):,}")

    if c["lat"] and c["lon"]:
        m = (df[c["lon"]].between(MAUI["lon_min"], MAUI["lon_max"]) &
             df[c["lat"]].between(MAUI["lat_min"], MAUI["lat_max"]))
        maui = df[m]
        print(f"Inside the Maui box: {len(maui):,}  ({len(maui)/max(len(df),1):.0%})")
    else:
        maui = df
        print("No coordinate columns found — cannot filter to Maui.")

    if c["county"] and c["county"] in df:
        print(f"\nBy county ({c['county']}):")
        print(df[c["county"]].value_counts().head(10).to_string())

    rule("3. FIRES PER YEAR  <- look for jumps; reporting is NOT constant")
    if c["year"]:
        per_year = maui[c["year"]].value_counts().sort_index()
        for y, n in per_year.items():
            print(f"  {y}  {n:>5,}  {'#' * min(int(n / max(per_year.max(), 1) * 50), 50)}")
        print(f"\n  median/yr {per_year.median():,.0f} | "
              f"min {per_year.min():,} ({per_year.idxmin()}) | "
              f"max {per_year.max():,} ({per_year.idxmax()})")
        print("\n  ASK YOURSELF: is a quiet year really quiet, or just "
              "under-reported?\n  Any year that looks anomalous is a finding "
              "for your write-up.")

    rule("4. COORDINATE PRECISION  <- the one most people miss")
    if c["lat"]:
        lat, lon = maui[c["lat"]], maui[c["lon"]]

        # Real GPS fixes have many decimal places. Values snapped to a county
        # or station centroid repeat exactly, and cluster on round numbers.
        dec = lat.astype(str).str.split(".").str[-1].str.len()
        print("Decimal places in LATITUDE:")
        print(dec.value_counts().sort_index().to_string())

        dupe_xy = maui.duplicated(subset=[c["lat"], c["lon"]], keep=False).sum()
        print(f"\nRecords sharing an EXACT coordinate with another: "
              f"{dupe_xy:,} ({dupe_xy/max(len(maui),1):.1%})")

        top = maui.groupby([c["lat"], c["lon"]]).size().sort_values(ascending=False)
        print("\nMost repeated coordinates (suspect centroid-snapping):")
        print(top.head(5).to_string())
        print("\n  WHY IT MATTERS: snapped points pile many fires onto one grid\n"
              "  cell. That cell then looks extremely dangerous and the real\n"
              "  locations look safe. Decide whether to drop low-precision\n"
              "  records, and SAY SO in the README.")

    rule("5. CAUSE")
    if c["cause"]:
        vc = maui[c["cause"]].fillna("(null)").value_counts()
        print((vc / len(maui) * 100).round(1).astype(str).add(" %").to_string())
        miss = vc.filter(like="Missing", axis=0).sum() + vc.get("(null)", 0)
        print(f"\n  Unknown/missing cause: {miss/max(len(maui),1):.1%}")
        print("  Human-caused ignition dominates Hawaii. If cause is largely\n"
              "  missing, that limits what a weather-only model can explain.")

    rule("6. POSSIBLE DUPLICATES")
    if c["date"] and c["lat"]:
        key = [c["date"], c["lat"], c["lon"]]
        d = maui.duplicated(subset=key, keep=False).sum()
        print(f"Same date AND same coordinate: {d:,} records")
        print("  Two agencies reporting one fire looks like two ignitions.\n"
              "  Our label is 'did an ignition occur here today', so these\n"
              "  collapse to one positive anyway — but count them.")

    rule("WRITE THESE DOWN")
    print("""Five sentences for your README, one per section above:
  - how many Maui records, over what period
  - whether reporting completeness is stable across years
  - what share of coordinates are precise enough to trust at 1 km
  - how much of the cause field is missing
  - what you chose to drop, and why

This is the 'data improvements' deliverable. Write it while it is fresh.""")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
