"""Named screening regions as state unions, from the Census 1:20m cartographic boundary file."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from ..corpus import common

REGIONS = {
    "iowa": ["IA"],
    "illinois": ["IL"],
    "indiana": ["IN"],
    "ohio": ["OH"],
    "kentucky": ["KY"],
    "cornbelt_core": ["IA", "IL", "IN", "OH"],
}
CENSUS_URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip"
CENSUS_DIR = common.RAW / "precip_homog" / "census"


def fetch(url: str, dest: Path) -> Path:
    """The one network door for precip_homog (tests monkeypatch it): download once, keep, reuse."""
    return common.fetch(url, dest)


@lru_cache(maxsize=None)
def region_geometry(name: str):
    """Union of the region's states as a shapely (multi)polygon in EPSG:4326."""
    import geopandas as gpd

    zp = fetch(CENSUS_URL, CENSUS_DIR / Path(CENSUS_URL).name)
    states = gpd.read_file(f"zip://{zp}").to_crs(4326)
    return states[states["STUSPS"].isin(REGIONS[name])].union_all()


def region_bbox(name: str) -> tuple[float, float, float, float]:
    """(west, south, east, north) in degrees."""
    return tuple(region_geometry(name).bounds)
