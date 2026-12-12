"""Gridded precipitation products as regional area-mean series (mm per year), Diem (2026) style.

Every grid cell whose centre falls inside the region polygon counts (not gauge cells: gauges are
product inputs and would damp a step), weighted by cell area (cos latitude on geographic grids).
Raw files stage once into data/raw/precip_homog/<product>/ and are reused. A fetcher that cannot
reach its source raises ProductUnavailable; callers record it and carry on.

    PRODUCTS[name](region, years, season) -> pd.Series (index year, mm), season 'annual'|'apr_sep'
"""
from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd
import rasterio
import rasterio.mask
from rasterio.features import geometry_mask

from ..corpus import common
from . import regions
from .reference import SEASONS, annual_series

RAW = common.RAW / "precip_homog"


class ProductUnavailable(RuntimeError):
    def __init__(self, name: str, reason: str):
        super().__init__(f"{name}: {reason}")
        self.name, self.reason = name, reason


def _get(product: str, url: str, filename: str):
    try:
        return regions.fetch(url, RAW / product / filename)
    except Exception as e:                       # network boundary: any failure means "source unreachable"
        raise ProductUnavailable(product, f"{url}: {e}") from e


def area_mean(source, geometry, transform=None, indexes=None) -> np.ndarray:
    """Per-band mean over cells inside geometry, weighted by cos(latitude) on geographic grids.

    source is a raster path (cropped to the geometry's bbox, nodata and file scale/offset applied)
    or an array (rows, cols) / (bands, rows, cols) in EPSG:4326 with its affine transform.
    """
    data, scale, offset, geographic = source, 1.0, 0.0, True
    if transform is None:
        with rasterio.open(source) as ds:
            data, transform = rasterio.mask.mask(ds, [geometry], crop=True, filled=False, indexes=indexes)
            idx = indexes or ds.indexes
            idx = [idx] if isinstance(idx, int) else idx
            scale = np.array([ds.scales[i - 1] for i in idx])
            offset = np.array([ds.offsets[i - 1] for i in idx])
            geographic = ds.crs is None or ds.crs.is_geographic
    data = np.ma.asarray(data, dtype=float)
    data = data[None] if data.ndim == 2 else data
    outside = geometry_mask([geometry], out_shape=data.shape[-2:], transform=transform)
    data = np.ma.masked_where(np.ma.getmaskarray(data) | ~np.isfinite(data.data) | outside, data)
    lat = transform.f + transform.e * (np.arange(data.shape[-2]) + 0.5)   # row centres (north-up grid)
    w = np.broadcast_to((np.cos(np.radians(lat)) if geographic else np.ones_like(lat))[:, None], data.shape[-2:])
    means = np.array([np.ma.average(b, weights=w) for b in data], dtype=float)
    return means * scale + offset


def _band_months(ds) -> pd.PeriodIndex:
    """Month of each band from the NetCDF time tags GDAL exposes ('days since ...')."""
    units = ds.tags()["time#units"]
    if not units.startswith("days since"):
        raise ValueError(f"unsupported time units {units!r}")
    origin = pd.Timestamp(units.split("since", 1)[1].strip())
    days = [float(ds.tags(i)["NETCDF_DIM_time"]) for i in ds.indexes]
    return (origin + pd.to_timedelta(days, unit="D")).to_period("M")


def monthly_area_means(path: str, region: str, years: range, season: str) -> pd.Series:
    """Monthly area means (PeriodIndex, mm) for the season's months of years, from one time-banded raster."""
    with rasterio.open(path) as ds:
        months = _band_months(ds)
    keep = [(i + 1, m) for i, m in enumerate(months) if m.year in years and m.month in SEASONS[season]]
    if not keep:
        return pd.Series(dtype=float, name="prcp_mm")
    vals = area_mean(path, regions.region_geometry(region), indexes=[i for i, _ in keep])
    return pd.Series(vals, index=pd.PeriodIndex([m for _, m in keep]), name="prcp_mm")


def _zip_raster(zp) -> str:
    """GDAL path of the grid inside a PRISM zip (COG .tif since 2025, .bil before)."""
    member = next(n for n in zipfile.ZipFile(zp).namelist() if n.endswith((".tif", ".bil")))
    return f"/vsizip/{zp}/{member}"


PRISM_URL = "https://services.nacse.org/prism/data/get/us/4km/ppt/{date}"


def prism_an(region: str, years: range, season: str = "annual") -> pd.Series:
    """PRISM AN (all networks) precipitation, 4 km (2.5 arcmin), CONUS, 1895-present.

    Source: PRISM web service https://services.nacse.org/prism/data/get/us/4km/ppt/<YYYY|YYYYMM>
    (the 2025 scheme; zip holding a COG). Annual uses the provider's annual grid; apr_sep sums
    the monthly grids for months 4-9. Licence: free for any use with attribution (PRISM Terms of Use).
    Citation: PRISM Group, Oregon State University, https://prism.oregonstate.edu.
    """
    geom = regions.region_geometry(region)
    out = {}
    for y in years:
        dates = [f"{y}"] if season == "annual" else [f"{y}{m:02d}" for m in SEASONS[season]]
        out[y] = sum(area_mean(_zip_raster(_get("prism_an", PRISM_URL.format(date=d), f"ppt_{d}.zip")),
                               geom)[0] for d in dates)
    return pd.Series(out, name="prcp_mm", dtype=float)


def prism_lt(region: str, years: range, season: str = "annual") -> pd.Series:
    """PRISM LT (long-term, stable-station networks) precipitation, 4 km, CONUS.

    Not published openly: the free PRISM web service serves only the AN (all-networks) grids, and LT
    is distributed by PRISM on request/subscription. This fetcher therefore always raises
    ProductUnavailable. Citation: PRISM Group, Oregon State University, https://prism.oregonstate.edu.
    """
    raise ProductUnavailable("prism_lt", "PRISM LT is not on the open PRISM web service (request/subscription only)")


NCLIMGRID_URL = "https://www.ncei.noaa.gov/data/nclimgrid-monthly/access/nclimgrid_prcp.nc"


def nclimgrid(region: str, years: range, season: str = "annual") -> pd.Series:
    """NOAA nClimGrid-Monthly precipitation, 1/24 degree (~5 km), CONUS, 1895-present.

    Source: NCEI single NetCDF https://www.ncei.noaa.gov/data/nclimgrid-monthly/access/nclimgrid_prcp.nc
    (variable prcp, mm), read with GDAL's NETCDF driver and cropped to the region bbox before masking.
    Licence: US Government work, public domain. Citation: Vose, R.S. et al. (2014) NOAA's Gridded
    Climate Divisional Dataset (CLIMDIV), J. Appl. Meteor. Climatol. 53:1232; doi:10.7289/V5SX6B56.
    """
    nc = _get("nclimgrid", NCLIMGRID_URL, "nclimgrid_prcp.nc")
    return annual_series(monthly_area_means(f'NETCDF:"{nc}":prcp', region, years, season), season)


TERRACLIMATE_URL = ("http://thredds.northwestknowledge.net:8080/thredds/fileServer/TERRACLIMATE_ALL/data/"
                    "TerraClimate_ppt_{year}.nc")


def terraclimate(region: str, years: range, season: str = "annual") -> pd.Series:
    """TerraClimate monthly precipitation, 1/24 degree (~4 km), global land, 1958-present.

    Source: one NetCDF per year (12 bands, variable ppt, mm)
    http://thredds.northwestknowledge.net:8080/thredds/fileServer/TERRACLIMATE_ALL/data/TerraClimate_ppt_<YYYY>.nc
    shortcut: full-globe files (~100 MB/yr); switch to the THREDDS NCSS bbox subset if disk or time bites.
    Licence: CC0. Citation: Abatzoglou, J.T. et al. (2018) TerraClimate, Scientific Data 5:170191.
    """
    parts = [monthly_area_means(f'NETCDF:"{_get("terraclimate", TERRACLIMATE_URL.format(year=y), f"TerraClimate_ppt_{y}.nc")}":ppt',
                                region, range(y, y + 1), season) for y in years]
    return annual_series(pd.concat(parts), season)


PRODUCTS = {"prism_an": prism_an, "prism_lt": prism_lt, "nclimgrid": nclimgrid, "terraclimate": terraclimate}
