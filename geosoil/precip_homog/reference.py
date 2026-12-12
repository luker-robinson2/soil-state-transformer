"""Fixed long-record COOP gauge reference series from NOAA GHCN-Daily (open S3, no login).

Diem (2026) screens gridded products against a stable set of COOP gauges; this builds the same
reference per region: COOP stations whose PRCP record spans 1980-2024 and is >= 95% complete.
"""
from __future__ import annotations

import pandas as pd
import shapely

from ..corpus import common
from . import regions

BASE = "https://noaa-ghcn-pds.s3.amazonaws.com"
GHCND = common.RAW / "precip_homog" / "ghcnd"
START, END = 1980, 2024
SEASONS = {"annual": range(1, 13), "apr_sep": range(4, 10)}
# column specs from the GHCN-Daily readme (0-based, end-exclusive)
_STATION_COLS = [(0, 11), (12, 20), (21, 30), (31, 37), (38, 40), (41, 71)]
_STATION_NAMES = ["id", "lat", "lon", "elev", "state", "name"]
_INVENTORY_COLS = [(0, 11), (12, 20), (21, 30), (31, 35), (36, 40), (41, 45)]
_INVENTORY_NAMES = ["id", "lat", "lon", "element", "first", "last"]
_CSV_NAMES = ["ID", "DATE", "ELEMENT", "DATA_VALUE", "M_FLAG", "Q_FLAG", "S_FLAG", "OBS_TIME"]


def _get(name: str):
    """Cached local copy of BASE/<name>."""
    return regions.fetch(f"{BASE}/{name}", GHCND / name.rsplit("/", 1)[-1])


def candidate_stations(region: str) -> pd.DataFrame:
    """COOP stations (id 'USC...') inside the region whose PRCP inventory covers START-END."""
    st = pd.read_fwf(_get("ghcnd-stations.txt"), colspecs=_STATION_COLS, names=_STATION_NAMES,
                     dtype={"id": str, "state": str, "name": str})
    inv = pd.read_fwf(_get("ghcnd-inventory.txt"), colspecs=_INVENTORY_COLS, names=_INVENTORY_NAMES,
                      dtype={"id": str, "element": str})
    ok = inv[(inv["element"] == "PRCP") & (inv["first"] <= START) & (inv["last"] >= END)]["id"]
    st = st[st["id"].str.startswith("USC") & st["id"].isin(ok)]
    inside = shapely.contains_xy(regions.region_geometry(region), st["lon"].to_numpy(), st["lat"].to_numpy())
    return st[inside].reset_index(drop=True)


def monthly_totals(station_csv) -> pd.Series:
    """Valid monthly PRCP totals in mm (PeriodIndex); Q-flagged days dropped, months need >= 90% of days."""
    df = pd.read_csv(station_csv, dtype=str, keep_default_na=False)
    if "ELEMENT" not in df.columns:              # headerless by_station file
        df = pd.read_csv(station_csv, dtype=str, keep_default_na=False, header=None, names=_CSV_NAMES)
    df = df[(df["ELEMENT"] == "PRCP") & (df["Q_FLAG"].str.strip() == "")]
    v = pd.to_numeric(df["DATA_VALUE"], errors="coerce")
    df = df.assign(mm=v / 10.0)[v.notna() & (v != -9999)]
    month = pd.to_datetime(df["DATE"], format="%Y%m%d").dt.to_period("M")
    g = df.groupby(month)["mm"].agg(["sum", "count"])
    valid = g["count"] >= 0.9 * g.index.days_in_month
    return g.loc[valid, "sum"].rename("prcp_mm")


def annual_series(monthly: pd.Series, season: str = "annual") -> pd.Series:
    """Yearly sums over the season's months; a year counts only if every one of its months is valid."""
    months = SEASONS[season]
    m = monthly[monthly.index.month.isin(months)]
    g = m.groupby(m.index.year).agg(["sum", "count"])
    return g.loc[g["count"] == len(months), "sum"].rename("prcp_mm")


def _station_annual(sid: str, season: str) -> pd.Series:
    a = annual_series(monthly_totals(_get(f"csv/by_station/{sid}.csv")), season)
    return a[(a.index >= START) & (a.index <= END)]


def select_reference(region: str, min_complete: float = 0.95) -> list[str]:
    """Candidate ids whose valid annual years cover >= min_complete of START-END."""
    need = min_complete * (END - START + 1)
    return [sid for sid in candidate_stations(region)["id"] if len(_station_annual(sid, "annual")) >= need]


def reference_series(region: str, season: str = "annual") -> tuple[pd.Series, dict]:
    """Regional mean of the selected stations' series (mean of stations present each year) + metadata."""
    ids = select_reference(region)
    table = pd.DataFrame({sid: _station_annual(sid, season) for sid in ids})
    return table.mean(axis=1).rename("prcp_mm"), {"n_stations": len(ids), "ids": ids}
