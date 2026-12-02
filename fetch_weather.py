"""
Fetch daily weather for the Oahu grid from the Open-Meteo archive API.

RUN THIS ON A MACHINE WITH INTERNET (your laptop, or a GitHub Codespace).

    python fetch_weather.py              # fetch everything
    python fetch_weather.py --resume     # continue after an interruption

Writes:
    data/raw/cells_oahu.parquet          grid cells -> weather point mapping
    data/raw/weather_oahu.parquet        daily weather per weather point

Upload BOTH.

Design notes
------------
Open-Meteo accepts MANY LOCATIONS IN ONE REQUEST (comma-separated lat/lon),
so the 25 weather points covering Oahu go out in 5 requests rather than 25.
Each response still carries 6,575 days x 9 variables per location, so the
batches are kept small enough that one slow response cannot stall everything.

Every completed batch is checkpointed to data/raw/_wx_parts/. Interrupting is
safe: rerun with --resume and it skips what is already on disk.

Why Open-Meteo instead of Daymet
--------------------------------
  - no account, no API key
  - native lat/lon, so no Lambert Conformal reprojection
  - INCLUDES WIND, which Daymet does not, and which this project had
    documented as its single largest missing driver

The trade-off is resolution: ERA5-Land reanalysis at ~9 km versus Daymet's
1 km. On an island whose leeward and windward sides differ enormously over a
few kilometres, 9 km cannot resolve the gradient that matters most. That is
documented in the README, and quantifying its cost is the next experiment.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
from src.islands import ISLANDS, land_mask          # noqa: E402
from src.panel import build_grid                     # noqa: E402

ISLAND = "oahu"
YEAR_START, YEAR_END = 2003, 2020      # Hawaii reporting collapses after 2020
GRID_KM = 1.0
WEATHER_RES = 0.1                      # ERA5-Land native spacing, degrees
BATCH = 5                              # locations per request
MAX_SLEEP = 300                        # refuse to block longer than this

# Open-Meteo's free tier is metered by DATA VOLUME, not request count: the
# weight of a call scales with locations x days x variables. One batch here is
# 5 locations x 6,575 days x 9 variables, so five of them can exhaust the
# hourly quota and the API answers with a Retry-After of ~an hour.
#
# Two levers when that happens, both exposed as flags:
#   --chunk-years N   split the date range into N-year pieces (lighter calls)
#   --batch-size K    fewer locations per call
# Partial progress is always on disk, so --resume picks up where it stopped.

URL = "https://archive-api.open-meteo.com/v1/archive"
DAILY = [
    "precipitation_sum",
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "shortwave_radiation_sum",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "et0_fao_evapotranspiration",
]

RENAME = {
    "precipitation_sum": "prcp",
    "temperature_2m_max": "tmax",
    "temperature_2m_min": "tmin",
    "temperature_2m_mean": "tmean",
    "shortwave_radiation_sum": "srad",
    "wind_speed_10m_max": "wind_max",
    "wind_gusts_10m_max": "gust_max",
    "wind_direction_10m_dominant": "wind_dir",
    "et0_fao_evapotranspiration": "et0",
}

PARTS = Path("data/raw/_wx_parts")


def weather_points(cells, res=WEATHER_RES):
    """
    Collapse 1 km cells onto the weather model's native grid.

    Fetching 1,895 separate points would be abusive and pointless -- ERA5-Land
    returns identical values for every cell inside one ~9 km box. Fetch each
    distinct weather cell once, then map back.
    """
    wlon = (np.round(cells.lon / res) * res).round(4)
    wlat = (np.round(cells.lat / res) * res).round(4)
    cells = cells.assign(wlon=wlon, wlat=wlat)
    pts = (cells[["wlon", "wlat"]].drop_duplicates()
           .sort_values(["wlat", "wlon"]).reset_index(drop=True))
    pts["point_id"] = np.arange(len(pts))
    return cells.merge(pts, on=["wlon", "wlat"], how="left"), pts


class RateLimited(Exception):
    """Quota exhausted for longer than we are willing to block."""

    def __init__(self, seconds):
        self.seconds = seconds
        super().__init__(f"rate limited for {seconds}s")


def fetch_window(batch, start, end, retries=4):
    """
    One request: several locations over one date window.

    Open-Meteo returns a JSON array when given multiple coordinates and a bare
    object when given one, so both shapes are handled.
    """
    params = {
        "latitude": ",".join(f"{v:.4f}" for v in batch.wlat),
        "longitude": ",".join(f"{v:.4f}" for v in batch.wlon),
        "start_date": start,
        "end_date": end,
        "daily": ",".join(DAILY),
        "timezone": "Pacific/Honolulu",
    }

    for attempt in range(retries):
        try:
            r = requests.get(URL, params=params, timeout=(15, 180))
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 20 * (attempt + 1)))
                if wait > MAX_SLEEP:
                    raise RateLimited(wait)
                print(f"      rate limited, waiting {wait}s", flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
            payload = r.json()
            if isinstance(payload, dict):
                payload = [payload]

            frames = []
            for loc, pid in zip(payload, batch.point_id):
                df = pd.DataFrame(loc["daily"]).rename(columns=RENAME)
                df["date"] = pd.to_datetime(df.pop("time"))
                df["point_id"] = pid
                # The API hands back the model's elevation for free -- a
                # terrain feature with no DEM download.
                df["elevation"] = float(loc.get("elevation", np.nan))
                frames.append(df)
            return pd.concat(frames, ignore_index=True)

        except RateLimited:
            raise
        except Exception as e:                        # noqa: BLE001
            if attempt == retries - 1:
                raise
            print(f"      {type(e).__name__}, retry {attempt + 1}/{retries - 1}",
                  flush=True)
            time.sleep(4 * (attempt + 1))


def fetch_batch(batch, chunk_years=0):
    """
    Fetch a batch, optionally splitting the date range into lighter calls.

    chunk_years=0 asks for the whole 2003-2020 span in one request. A positive
    value splits it, which lowers each call's weight against the quota at the
    cost of more round trips.
    """
    if chunk_years <= 0:
        return fetch_window(batch, f"{YEAR_START}-01-01", f"{YEAR_END}-12-31")

    frames = []
    for y0 in range(YEAR_START, YEAR_END + 1, chunk_years):
        y1 = min(y0 + chunk_years - 1, YEAR_END)
        frames.append(fetch_window(batch, f"{y0}-01-01", f"{y1}-12-31"))
        time.sleep(1.0)
    return pd.concat(frames, ignore_index=True)


def main(resume=False, batch_size=BATCH, chunk_years=0):
    out = Path("data/raw")
    out.mkdir(parents=True, exist_ok=True)
    PARTS.mkdir(parents=True, exist_ok=True)

    print(f"building {ISLAND} grid at {GRID_KM} km ...")
    grid = build_grid(ISLANDS[ISLAND], grid_km=GRID_KM)
    grid = grid[land_mask(grid.lon, grid.lat)].reset_index(drop=True)
    cells, pts = weather_points(grid)

    days = (pd.Timestamp(f"{YEAR_END}-12-31")
            - pd.Timestamp(f"{YEAR_START}-01-01")).days + 1
    batches = [pts.iloc[i:i + batch_size] for i in range(0, len(pts), batch_size)]

    print(f"  {len(grid):,} land cells")
    print(f"  {len(pts)} weather points at {WEATHER_RES}deg (~{WEATHER_RES*111:.0f} km)")
    print(f"  {days:,} days each -> {len(pts)*days:,} rows")
    print(f"  {len(batches)} requests of up to {batch_size} locations\n")

    # Migrate checkpoints written by the earlier batch-indexed naming, so an
    # interrupted run from a previous version is not refetched (which would
    # burn quota for data already on disk).
    legacy = sorted(PARTS.glob("batch_*.parquet"))
    if legacy:
        print(f"  migrating {len(legacy)} legacy checkpoint file(s) ...")
        for lp in legacy:
            for pid, g in pd.read_parquet(lp).groupby("point_id"):
                g.to_parquet(PARTS / f"point_{int(pid):03d}.parquet", index=False)
            lp.unlink()
        n = len(list(PARTS.glob("point_*.parquet")))
        print(f"  {n}/{len(pts)} weather points already saved\n")

    t0 = time.time()
    for i, b in enumerate(batches, 1):
        # Checkpoint by POINT ID, not batch index: that way --batch-size or
        # --chunk-years can change between runs without invalidating work
        # already on disk.
        todo = b[[not (PARTS / f"point_{int(p):03d}.parquet").exists()
                  for p in b.point_id]] if resume else b
        if not len(todo):
            print(f"  [{i}/{len(batches)}] already on disk, skipping")
            continue

        print(f"  [{i}/{len(batches)}] {len(todo)} locations ...",
              end=" ", flush=True)
        ts = time.time()
        try:
            df = fetch_batch(todo, chunk_years=chunk_years)
        except RateLimited as rl:
            ready = time.strftime("%H:%M", time.localtime(time.time() + rl.seconds))
            done = len(list(PARTS.glob("point_*.parquet")))
            print(f"\n\n  QUOTA EXHAUSTED. The API wants {rl.seconds//60} more "
                  f"minutes (about {ready} local).")
            print(f"  {done}/{len(pts)} weather points are saved in {PARTS}/ "
                  f"-- nothing is lost.\n")
            print("  Options:")
            print("    wait, then:  python fetch_weather.py --resume")
            print("    or smaller:  python fetch_weather.py --resume "
                  "--chunk-years 6 --batch-size 2")
            print("\n  The second splits the remaining work into lighter calls,")
            print("  which sometimes slips under the quota immediately.")
            sys.exit(2)

        for pid, g in df.groupby("point_id"):
            g.to_parquet(PARTS / f"point_{int(pid):03d}.parquet", index=False)
        print(f"{len(df):,} rows in {time.time()-ts:.0f}s")
        if i < len(batches):
            time.sleep(1.5)                            # be polite to a free API

    weather = pd.concat(
        [pd.read_parquet(p) for p in sorted(PARTS.glob("point_*.parquet"))],
        ignore_index=True,
    )

    cells_path = out / f"cells_{ISLAND}.parquet"
    wx_path = out / f"weather_{ISLAND}.parquet"
    cells[["cell_id", "lon", "lat", "point_id"]].to_parquet(cells_path, index=False)
    weather.to_parquet(wx_path, index=False)

    got = weather.point_id.nunique()
    print(f"\ndone in {time.time()-t0:.0f}s")
    print(f"  {got}/{len(pts)} weather points, {len(weather):,} rows")
    if got < len(pts):
        print("  WARNING: incomplete. Rerun with --resume")
    print(f"\nwrote {cells_path} ({cells_path.stat().st_size/1e3:.0f} KB)")
    print(f"wrote {wx_path} ({wx_path.stat().st_size/1e6:.1f} MB)")
    print(f"\nPanel will be {len(cells):,} cells x {days:,} days "
          f"= {len(cells)*days:,} cell-days.")
    print("Upload both parquet files.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true",
                    help="skip batches already saved in data/raw/_wx_parts/")
    ap.add_argument("--batch-size", type=int, default=BATCH,
                    help="locations per request (lower = lighter calls)")
    ap.add_argument("--chunk-years", type=int, default=0,
                    help="split the date range into N-year pieces")
    a = ap.parse_args()
    main(resume=a.resume, batch_size=a.batch_size, chunk_years=a.chunk_years)
