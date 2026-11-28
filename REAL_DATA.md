# Swapping in the real data

The pipeline already runs end to end on synthetic data. To go live you
implement **one function** — `load_real()` in `run.py` — which must return the
same three objects the synthetic loader returns:

| object | required columns |
|---|---|
| `cells` | `cell_id, lon, lat, elevation` — **land-masked** |
| `weather` | `cell_id, date, prcp, tmax, tmin, vp, srad` |
| `fires` | FPA-FOD rows with `lon`, `lat`, `DISCOVERY_DATE` |

Nothing downstream changes. Also set `GRID_KM["real"] = 1.0` to match whatever
spacing you build the grid at — a mismatch here silently sends every fire into
the wrong cell (it bit us during development; `run.py` now warns).

---

## 1. Ignitions — FPA-FOD

Download the 7th edition (1992–2024):
<https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.7>

Unzip to `data/raw/`. You want the SpatiaLite `.sqlite` file.

**Check the schema before trusting the query in `panel.py`** — column names
have shifted between editions:

```python
import sqlite3, pandas as pd
con = sqlite3.connect("data/raw/FPA_FOD_20260615.sqlite")
print(pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'", con))
print(pd.read_sql_query("SELECT * FROM Fires LIMIT 5", con).T)
```

Then `load_fpa_fod_maui()` works as written.

### Profile it before you model (do not skip)

This is the part that maps directly onto the Hawaiian Electric posting's
"inform potential data or program improvements". Write down:

- **fires per year** — reporting completeness is *not* constant; plot it
- **coordinate precision** — what share are real GPS fixes vs. snapped to a
  station or county centroid? Snapped points will pile onto a few cells and
  distort everything
- **cause distribution** — how much is `Missing data/not specified`?
- **duplicate records** — same fire reported by two agencies

Save this as `notebooks/01_profile_fpa_fod.ipynb`. It is a deliverable, not
housekeeping.

---

## 2. Weather — Daymet V4

<https://daac.ornl.gov/DAYMET/guides/Daymet_Daily_V4.html>

**Hawaii is a separate regional file.** Do not grab the North America mosaic.
And note that gridMET — the usual choice for US fire work — is CONUS-only and
excludes Hawaii entirely.

Variables you need: `prcp`, `tmax`, `tmin`, `vp`, `srad`.

```bash
pip install xarray netCDF4 rioxarray geopandas
```

Extraction sketch:

```python
import xarray as xr
ds = xr.open_mfdataset("data/raw/daymet_v4_*_hi_*.nc")
# Daymet is in Lambert Conformal Conic, NOT lat/lon.
# Reproject your cell centroids into the Daymet CRS before selecting,
# or reproject the grid to EPSG:4326. Do not assume it is lat/lon.
pts = ds.sel(x=xr.DataArray(cell_x, dims="cell"),
             y=xr.DataArray(cell_y, dims="cell"), method="nearest")
weather = pts.to_dataframe().reset_index()
```

The projection step is the fiddliest part of the whole project. Budget an
afternoon.

---

## 3. Land mask + elevation

Hawaii Statewide GIS: <https://geodata.hawaii.gov>

You need a Maui coastline polygon. **Apply it.** Roughly two-thirds of the
Maui bounding box is ocean, and leaving ocean cells in silently deflates your
base rate and corrupts every number downstream.

```python
import geopandas as gpd
grid = gpd.GeoDataFrame(grid, geometry=gpd.points_from_xy(grid.lon, grid.lat),
                        crs="EPSG:4326")
cells = gpd.sjoin(grid, maui_polygon, predicate="within").drop(columns="index_right")
```

Elevation: any DEM sampled at cell centroids (USGS 3DEP, or SRTM via `elevation`).

---

## 4. Expected scale

| | synthetic demo | real |
|---|---|---|
| grid | 2 km, 300 cells | 1 km, ~1,900 cells |
| cell-days | 2.3 M | ~15 M |
| fires | 1,201 | check FPA-FOD |

At 15 M rows, pandas gets uncomfortable. Swap the panel assembly to DuckDB or
Polars — the feature functions in `panel.py` are the only part that needs
rewriting, and `add_dryness_features` is the one to port first (its grouped
rolling windows are the bottleneck).

---

## 5. v2, once it runs

- **ERA5 10 m wind** (Copernicus CDS, free, registration required). Wind is the
  biggest missing driver. Budget for CDS queue time. Its 0.25° grid is coarse
  for an island chain — say so.
- **Fuels**: invasive grass cover drives much of Hawaii's fire risk.
- **Infrastructure**: distance to road / powerline / structure. Human ignition
  dominates the record.

Each of these gives you a second result worth reporting: *how much does
calibration improve when the missing variable is added?* That quantified
answer is exactly the "data improvements" recommendation.
