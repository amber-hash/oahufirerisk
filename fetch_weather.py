"""
Fetch daily weather for the Oahu grid from the Open-Meteo archive API.

RUN THIS ON YOUR OWN MACHINE -- it needs internet access.

    python fetch_weather.py

Writes data/raw/weather_oahu.parquet (a few MB). Upload that file.

Why Open-Meteo instead of Daymet
--------------------------------
  - no account, no API key, no authentication dance
  - returns plain lat/lon, so no Lambert Conformal reprojection
  - INCLUDES WIND, which Daymet does not. Wind was the single biggest
    documented gap in this model, and in Hawaii it is the dominant driver of
    fire spread.

The trade-off is resolution: the archive is ERA5-Land reanalysis at about
9 km, versus Daymet's 1 km. On an island whose leeward and windward sides
differ enormously over a few kilometres, 9 km cannot resolve the gradient
that matters most. That is a real limitation, it is documented in the README,
and quantifying its cost is the project's headline data recommendation.

Politeness: this hits a free public API roughly 30 times. Keep the delay.
"""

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


def weather_points(cells, res=WEATHER_RES):
    """
    Collapse the 1 km cells onto the weather model's native grid.

    Fetching 1,895 separate points would be abusive and pointless: ERA5-Land
    would return the same values for every cell inside a 9 km box. We fetch
    each distinct weather cell once and map it back.
    """
    wlon = np.round(cells.lon / res) * res
    wlat = np.round(cells.lat / res) * res
    key = pd.DataFrame({"wlon": wlon.round(4), "wlat": wlat.round(4)})
    cells = cells.assign(wlon=key.wlon, wlat=key.wlat)
    pts = key.drop_duplicates().reset_index(drop=True)
    pts["point_id"] = np.arange(len(pts))
    cells = cells.merge(pts, on=["wlon", "wlat"], how="left")
    return cells, pts


def fetch_point(lat, lon, retries=4):
    params = {
        "latitude": round(float(lat), 4),
        "longitude": round(float(lon), 4),
        "start_date": f"{YEAR_START}-01-01",
        "end_date": f"{YEAR_END}-12-31",
        "daily": ",".join(DAILY),
        "timezone": "Pacific/Honolulu",
    }
    for attempt in range(retries):
        try:
            r = requests.get(URL, params=params, timeout=120)
            if r.status_code == 429:         # rate limited
                time.sleep(20 * (attempt + 1))
                continue
            r.raise_for_status()
            j = r.json()
            df = pd.DataFrame(j["daily"]).rename(columns=RENAME)
            df["date"] = pd.to_datetime(df.pop("time"))
            # The API returns the model's elevation for the point -- free
            # terrain feature, no DEM download needed.
            df["elevation"] = float(j.get("elevation", np.nan))
            return df
        except Exception as e:                # noqa: BLE001
            if attempt == retries - 1:
                raise
            print(f"      retry {attempt + 1} after {type(e).__name__}")
            time.sleep(5 * (attempt + 1))


def main():
    out = Path("data/raw")
    out.mkdir(parents=True, exist_ok=True)

    print(f"building {ISLAND} grid at {GRID_KM} km ...")
    grid = build_grid(ISLANDS[ISLAND], grid_km=GRID_KM)
    grid = grid[land_mask(grid.lon, grid.lat)].reset_index(drop=True)
    print(f"  {len(grid):,} land cells")

    cells, pts = weather_points(grid)
    print(f"  {len(pts)} distinct weather points at {WEATHER_RES}deg "
          f"(~{WEATHER_RES * 111:.0f} km)")

    days = (pd.Timestamp(f"{YEAR_END}-12-31")
            - pd.Timestamp(f"{YEAR_START}-01-01")).days + 1
    print(f"  {days:,} days per point -> {len(pts) * days:,} rows total\n")

    frames = []
    for i, row in pts.iterrows():
        print(f"  [{i + 1:>3}/{len(pts)}] {row.wlat:.2f}, {row.wlon:.2f} ...",
              end=" ", flush=True)
        df = fetch_point(row.wlat, row.wlon)
        df["point_id"] = row.point_id
        frames.append(df)
        print(f"{len(df):,} days")
        time.sleep(1.2)                      # be polite to a free API

    weather = pd.concat(frames, ignore_index=True)

    # Expand weather points back out to the 1 km cells.
    full = cells[["cell_id", "lon", "lat", "point_id"]].merge(
        weather, on="point_id", how="left"
    )

    cells_path = out / f"cells_{ISLAND}.parquet"
    wx_path = out / f"weather_{ISLAND}.parquet"
    cells[["cell_id", "lon", "lat", "point_id"]].to_parquet(cells_path, index=False)
    weather.to_parquet(wx_path, index=False)

    print(f"\nwrote {cells_path}")
    print(f"wrote {wx_path}  "
          f"({wx_path.stat().st_size / 1e6:.1f} MB, {len(weather):,} rows)")
    print(f"\nExpanded panel would be {len(full):,} cell-days.")
    print("Upload BOTH parquet files.")


if __name__ == "__main__":
    main()
