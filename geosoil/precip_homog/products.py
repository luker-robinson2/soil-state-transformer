"""Gridded precipitation products as regional area-mean series (mm per year), Diem (2026) style.

Every grid cell whose centre falls inside the region polygon counts (not gauge cells: gauges are
product inputs and would damp a step), weighted by cell area (cos latitude on geographic grids).
Raw files stage once into data/raw/precip_homog/<product>/ and are reused. A fetcher that cannot
reach its source raises ProductUnavailable; callers record it and carry on.

    PRODUCTS[name](region, years, season) -> pd.Series (index year, mm), season 'annual'|'apr_sep'
"""
from __future__ import annotations

import json
import math
import zipfile

import numpy as np
import pandas as pd
import rasterio
import rasterio.mask
import shapely
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom
from shapely.geometry import mapping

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

    source is a raster path (cropped to the geometry's bbox, nodata and file scale/offset applied;
    on a projected grid such as Daymet's Lambert Conformal the EPSG:4326 geometry is reprojected to
    the file CRS first) or an array (rows, cols) / (bands, rows, cols) in EPSG:4326 with its transform.
    """
    data, scale, offset, geographic = source, 1.0, 0.0, True
    if transform is None:
        with rasterio.open(source) as ds:
            if ds.crs is not None and not ds.crs.is_geographic:
                geometry = transform_geom("EPSG:4326", ds.crs, mapping(geometry))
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


def _nc(path, var: str) -> str:
    """GDAL path of one variable in a NetCDF file (tests swap this to read GeoTIFF stand-ins)."""
    return f'NETCDF:"{path}":{var}'


def _ncss(base: str, var: str, bbox, extra: str = "") -> str:
    """THREDDS NetCDF Subset Service query for var over a (west, south, east, north) bbox."""
    w, s, e, n = bbox
    return f"{base}?var={var}&north={n:.4f}&west={w:.4f}&east={e:.4f}&south={s:.4f}&horizStride=1{extra}&accept=netcdf"


DAYMET_URL = "https://thredds.daac.ornl.gov/thredds/ncss/grid/ornldaac/{ds}/daymet_v4_prcp_{kind}_na_{year}.nc"
EARTHDATA = "Earthdata login required"


def _daymet_get(url: str, filename: str):
    try:
        nc = _get("daymet", url, filename)
    except ProductUnavailable as e:
        if getattr(e.__cause__, "code", None) == 401:
            raise ProductUnavailable("daymet", EARTHDATA) from e
        raise
    with open(nc, "rb") as f:
        login_page = f.read(1) == b"<"           # Earthdata redirect served an HTML login page with 200
    if login_page:
        nc.unlink()
        raise ProductUnavailable("daymet", EARTHDATA)
    return nc


def daymet(region: str, years: range, season: str = "annual") -> pd.Series:
    """Daymet V4 R1 precipitation, 1 km Lambert Conformal Conic, North America, 1980-present.

    Source: ORNL DAAC THREDDS NetCDF Subset Service, region bbox, variable prcp (mm):
    annual totals daymet_v4_prcp_annttl_na_<YYYY>.nc (dataset 2130) for 'annual', monthly totals
    daymet_v4_prcp_monttl_na_<YYYY>.nc (dataset 2131, bands Jan-Dec) summed over Apr-Sep for 'apr_sep'.
    The region polygon is reprojected to the file's LCC CRS before masking (area_mean does it).
    Licence: free with citation (ORNL DAAC data use policy). Citation: Thornton, M.M. et al. (2022)
    Daymet: Annual/Monthly Climate Summaries on a 1-km Grid for North America, Version 4 R1, ORNL DAAC,
    doi:10.3334/ORNLDAAC/2130 and 10.3334/ORNLDAAC/2131.
    """
    geom, bbox = regions.region_geometry(region), regions.region_bbox(region)
    ds, kind = ("2130", "annttl") if season == "annual" else ("2131", "monttl")
    out = {}
    for y in years:
        url = _ncss(DAYMET_URL.format(ds=ds, kind=kind, year=y), "prcp", bbox)
        nc = _daymet_get(url, f"daymet_{region}_{kind}_{y}.nc")
        out[y] = area_mean(_nc(nc, "prcp"), geom, indexes=None if season == "annual" else list(SEASONS[season])).sum()
    return pd.Series(out, name="prcp_mm", dtype=float)


GRIDMET_URL = "http://thredds.northwestknowledge.net:8080/thredds/ncss/MET/pr/pr_{year}.nc"


def _sum_daily(daily: str, grids: dict) -> None:
    """Sum a daily time-banded raster to one grid per season (GeoTIFF at grids[season])."""
    with rasterio.open(daily) as ds:
        months = _band_months(ds).month
        data = ds.read(masked=True).astype("float32") * ds.scales[0] + ds.offsets[0]
        profile = dict(driver="GTiff", height=ds.height, width=ds.width, count=1, dtype="float32",
                       crs=ds.crs, transform=ds.transform, nodata=np.nan)
    for season, path in grids.items():
        with rasterio.open(path, "w", **profile) as out:
            out.write(data[np.isin(months, SEASONS[season])].sum(axis=0).filled(np.nan), 1)


def gridmet(region: str, years: range, season: str = "annual") -> pd.Series:
    """gridMET daily precipitation, 1/24 degree (~4 km), CONUS, 1979-present.

    Source: Northwest Knowledge THREDDS NetCDF Subset Service, region bbox, pr_<YYYY>.nc (variable
    precipitation_amount, mm/day). Each year's daily subset is summed to annual and Apr-Sep grids
    (pr_<region>_<YYYY>_<season>.tif), then deleted so the cache stays small. Licence: CC0.
    Citation: Abatzoglou, J.T. (2013) Development of gridded surface meteorological data for
    ecological applications and modelling, Int. J. Climatol. 33:121.
    """
    geom, bbox = regions.region_geometry(region), regions.region_bbox(region)
    out = {}
    for y in years:
        grids = {k: RAW / "gridmet" / f"pr_{region}_{y}_{k}.tif" for k in SEASONS}
        if not grids[season].exists():
            url = _ncss(GRIDMET_URL.format(year=y), "precipitation_amount", bbox,
                        f"&time_start={y}-01-01T00:00:00Z&time_end={y}-12-31T23:59:59Z")
            daily = _get("gridmet", url, f"pr_{region}_{y}.nc")
            _sum_daily(_nc(daily, "precipitation_amount"), grids)
            daily.unlink()
        out[y] = area_mean(str(grids[season]), geom)[0]
    return pd.Series(out, name="prcp_mm", dtype=float)


CHIRPS_URL = "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_monthly/tifs/chirps-v2.0.{year}.{month:02d}.tif.gz"
CHIRPS_START = 1981


def chirps(region: str, years: range, season: str = "annual") -> pd.Series:
    """CHIRPS v2.0 monthly precipitation, 0.05 degree, 50S-50N land, 1981-present.

    The record starts in 1981, so every year before 1981 (e.g. 1980) is NaN and is not fetched.
    Source: monthly global GeoTIFFs https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_monthly/tifs/
    chirps-v2.0.<YYYY>.<MM>.tif.gz, read in place through GDAL /vsigzip/. Licence: CC0 (public domain).
    Citation: Funk, C. et al. (2015) The climate hazards infrared precipitation with stations,
    Scientific Data 2:150066.
    """
    geom = regions.region_geometry(region)
    out = {}
    for y in years:
        out[y] = np.nan if y < CHIRPS_START else sum(
            area_mean(f"/vsigzip/{_get('chirps', CHIRPS_URL.format(year=y, month=m), f'chirps-v2.0.{y}.{m:02d}.tif.gz')}",
                      geom)[0] for m in SEASONS[season])
    return pd.Series(out, name="prcp_mm", dtype=float)


POWER_URL = ("https://power.larc.nasa.gov/api/temporal/monthly/regional?parameters=PRECTOTCORR&community=AG"
             "&longitude-min={w:.3f}&longitude-max={e:.3f}&latitude-min={s:.3f}&latitude-max={n:.3f}"
             "&start={start}&end={end}&format=JSON")
POWER_START, POWER_MAX_DEG = 1981, 10.0


def _tiles(w: float, s: float, e: float, n: float, size: float = POWER_MAX_DEG):
    """Split a bbox into equal tiles no wider or taller than size degrees."""
    xs = np.linspace(w, e, max(1, math.ceil((e - w) / size)) + 1)
    ys = np.linspace(s, n, max(1, math.ceil((n - s) / size)) + 1)
    return [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for i in range(len(xs) - 1) for j in range(len(ys) - 1)]


def nasa_power(region: str, years: range, season: str = "annual") -> pd.Series:
    """NASA POWER PRECTOTCORR (bias-corrected precipitation), 0.5 x 0.625 degree, global, 1981-present.

    Source: POWER regional monthly API https://power.larc.nasa.gov/api/temporal/monthly/regional
    (community AG; boxes over 10 x 10 degrees are tiled and the points mosaicked). PRECTOTCORR is
    mm/day, multiplied by the days in each month; grid points inside the region are averaged with
    cos(latitude) weights. Soilmetrix uses this variable in its covariates. Licence: free, no
    restrictions (NASA open data). Citation: NASA Langley Research Center POWER Project.
    """
    geom = regions.region_geometry(region)
    start, end = max(years.start, POWER_START), years.stop - 1
    rows = []
    for w, s, e, n in _tiles(*regions.region_bbox(region)):
        url = POWER_URL.format(w=w, s=s, e=e, n=n, start=start, end=end)
        doc = json.loads(_get("nasa_power", url, f"{region}_{start}_{end}_{w:.2f}_{s:.2f}.json").read_text())
        for f in doc["features"]:
            lon, lat = f["geometry"]["coordinates"][:2]
            rows += [(lon, lat, k, v) for k, v in f["properties"]["parameter"]["PRECTOTCORR"].items()
                     if not k.endswith("13")]         # YYYY13 is the annual mean
    df = pd.DataFrame(rows, columns=["lon", "lat", "ym", "v"]).drop_duplicates(["lon", "lat", "ym"])
    df = df[shapely.contains_xy(geom, df["lon"], df["lat"]) & (df["v"] > -999)]
    month = pd.PeriodIndex(pd.to_datetime(df["ym"], format="%Y%m"), freq="M")
    w = np.cos(np.radians(df["lat"].to_numpy()))
    mm = df["v"].to_numpy() * month.days_in_month
    monthly = pd.Series(mm * w).groupby(month).sum() / pd.Series(w).groupby(month).sum()
    return annual_series(monthly, season)


PRODUCTS = {"prism_an": prism_an, "prism_lt": prism_lt, "nclimgrid": nclimgrid, "terraclimate": terraclimate,
            "daymet": daymet, "gridmet": gridmet, "chirps": chirps, "nasa_power": nasa_power}
