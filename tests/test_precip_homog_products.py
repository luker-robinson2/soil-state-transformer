"""precip_homog product fetchers: offline, synthetic rasters in tmp_path, no network."""
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from geosoil.precip_homog import products as P
from geosoil.precip_homog import regions

T = from_origin(-91.0, 44.0, 1.0, 1.0)            # 1-degree cells; row centres at 43.5, 42.5, 41.5 N
REGION = box(-91.0, 41.0, -89.0, 44.0)             # first two columns; the third is outside


def _tif(path, bands, months=None, origin="1900-01-01", nodata=None):
    bands = np.asarray(bands, dtype="float32")
    with rasterio.open(path, "w", driver="GTiff", height=3, width=3, count=len(bands), dtype="float32",
                       crs="EPSG:4326", transform=T, nodata=nodata) as ds:
        ds.write(bands)
        if months is not None:                     # the time tags GDAL's NETCDF driver exposes
            ds.update_tags(**{"time#units": f"days since {origin} 00:00:00"})
            for i, m in enumerate(months, 1):
                ds.update_tags(i, NETCDF_DIM_time=str((pd.Timestamp(m) - pd.Timestamp(origin)).days + 14))
    return str(path)


def _hand(grid):
    w = np.cos(np.radians([43.5, 42.5, 41.5]))[:, None] * np.ones((3, 2))
    return (np.asarray(grid)[:, :2] * w).sum() / w.sum()


GRID = [[10, 20, 1000], [30, 40, 1000], [50, 60, 1000]]


def test_area_mean_path_excludes_outside_and_weights_by_latitude(tmp_path):
    got = P.area_mean(_tif(tmp_path / "a.tif", [GRID]), REGION)
    assert got[0] == pytest.approx(_hand(GRID))
    assert got[0] != pytest.approx(np.mean(np.asarray(GRID)[:, :2]))   # weighting matters


def test_area_mean_array_and_nodata(tmp_path):
    assert P.area_mean(np.array(GRID, float), REGION, transform=T)[0] == pytest.approx(_hand(GRID))
    g = [[10, 20, 1000], [30, -9999, 1000], [50, 60, 1000]]
    got = P.area_mean(_tif(tmp_path / "n.tif", [g], nodata=-9999), REGION)[0]
    w = np.cos(np.radians([43.5, 43.5, 42.5, 41.5, 41.5]))
    assert got == pytest.approx((np.array([10, 20, 30, 50, 60]) * w).sum() / w.sum())


@pytest.fixture
def region(monkeypatch):
    monkeypatch.setattr(regions, "region_geometry", lambda name: REGION)


def test_monthly_to_annual_and_apr_sep(tmp_path, region):
    months = pd.period_range("2001-01", "2002-12", freq="M")
    vals = np.arange(1, 25)                          # month k of the stack is k mm everywhere
    path = _tif(tmp_path / "m.tif", [np.full((3, 3), v) for v in vals], [m.to_timestamp() for m in months])
    ann = P.annual_series(P.monthly_area_means(path, "x", range(2001, 2003), "annual"), "annual")
    assert ann.to_dict() == pytest.approx({2001: sum(range(1, 13)), 2002: sum(range(13, 25))})
    aps = P.annual_series(P.monthly_area_means(path, "x", range(2002, 2003), "apr_sep"), "apr_sep")
    assert aps.to_dict() == pytest.approx({2002: sum(range(16, 22))})


def test_prism_an_reads_zip_and_reuses_annual_grid(tmp_path, region, monkeypatch):
    import zipfile
    tif = _tif(tmp_path / "prism_ppt_us_25m_2005.tif", [GRID])
    served = []

    def fake_fetch(url, dest):
        served.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as z:
            z.write(tif, "prism_ppt_us_25m_2005.tif")
        return dest

    monkeypatch.setattr(regions, "fetch", fake_fetch)
    monkeypatch.setattr(P, "RAW", tmp_path / "raw")
    assert P.prism_an("x", range(2005, 2006)).to_dict() == pytest.approx({2005: _hand(GRID)})
    assert served == ["https://services.nacse.org/prism/data/get/us/4km/ppt/2005"]
    assert P.prism_an("x", range(2005, 2006), "apr_sep")[2005] == pytest.approx(6 * _hand(GRID))


def test_fetch_failure_raises_product_unavailable(tmp_path, region, monkeypatch):
    def boom(url, dest):
        raise OSError("network disabled")

    monkeypatch.setattr(regions, "fetch", boom)
    monkeypatch.setattr(P, "RAW", tmp_path / "raw")
    for name in P.PRODUCTS:
        with pytest.raises(P.ProductUnavailable) as e:
            P.PRODUCTS[name]("x", range(2005, 2006), "annual")
        assert e.value.name == name


def test_registry_names():
    assert sorted(P.PRODUCTS) == ["chirps", "daymet", "gridmet", "nasa_power", "nclimgrid", "prism_an",
                                  "prism_lt", "terraclimate"]


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """Offline fetch: serve(url, dest) writes the file; returns the list of URLs requested."""
    served = []
    monkeypatch.setattr(P, "RAW", tmp_path / "raw")
    monkeypatch.setattr(P, "_nc", lambda path, var: str(path))      # GeoTIFF stand-ins for NetCDF

    def use(serve):
        def fake_fetch(url, dest):
            served.append(url)
            dest.parent.mkdir(parents=True, exist_ok=True)
            serve(url, dest)
            return dest
        monkeypatch.setattr(regions, "fetch", fake_fetch)
        return served
    return use


def test_nasa_power_mm_per_day_to_monthly_mm_and_tiles_wide_box(region, monkeypatch, staged):
    import json
    monkeypatch.setattr(regions, "region_geometry", lambda name: box(-100.0, 40.0, -85.0, 45.0))   # 15 deg wide
    months = {f"2001{m:02d}": 2.0 for m in range(1, 13)} | {"200113": 2.0}

    def point(lon, lat, v):
        return {"geometry": {"coordinates": [lon, lat, 300.0]},
                "properties": {"parameter": {"PRECTOTCORR": {k: v for k in months}}}}

    def serve(url, dest):     # every tile returns the same inside points (mosaic dedupes) and one outside
        dest.write_text(json.dumps({"features": [point(-95.0, 42.0, 2.0), point(-90.0, 43.0, 2.0),
                                                 point(-120.0, 42.0, 100.0)]}))

    served = staged(serve)
    assert P.nasa_power("x", range(2001, 2002)).to_dict() == pytest.approx({2001: 2.0 * 365})
    assert len(served) == 2
    assert "longitude-min=-100.000&longitude-max=-92.500" in served[0]
    assert "longitude-min=-92.500&longitude-max=-85.000" in served[1]
    assert P.nasa_power("x", range(2001, 2002), "apr_sep")[2001] == pytest.approx(2.0 * 183)


def test_gridmet_sums_daily_to_season_grids_and_drops_daily(region, staged):
    days = [d for m in range(1, 13) for d in (pd.Timestamp(2001, m, 1), pd.Timestamp(2001, m, 10))]
    served = staged(lambda url, dest: _tif(dest, [np.full((3, 3), d.month) for d in days], days))
    assert P.gridmet("x", range(2001, 2002))[2001] == pytest.approx(2 * sum(range(1, 13)))
    assert P.gridmet("x", range(2001, 2002), "apr_sep")[2001] == pytest.approx(2 * sum(range(4, 10)))
    assert len(served) == 1 and "time_start=2001-01-01" in served[0]
    cache = sorted(p.name for p in (P.RAW / "gridmet").iterdir())
    assert cache == ["pr_x_2001_annual.tif", "pr_x_2001_apr_sep.tif"]     # daily subset deleted


def test_chirps_1980_is_nan(tmp_path, region, staged):
    import gzip
    tif = _tif(tmp_path / "c.tif", [GRID])
    served = staged(lambda url, dest: dest.write_bytes(gzip.compress(open(tif, "rb").read())))
    got = P.chirps("x", range(1980, 1982))
    assert np.isnan(got[1980]) and got[1981] == pytest.approx(12 * _hand(GRID))
    assert len(served) == 12 and all(".1981." in u for u in served)


DAYMET_LCC = "+proj=lcc +lat_1=25 +lat_2=60 +lat_0=42.5 +lon_0=-100 +x_0=0 +y_0=0 +ellps=WGS84 +units=m"
LCC_T = from_origin(0.0, 400_000.0, 100_000.0, 100_000.0)   # 4x4 grid of 100 km cells


def test_daymet_reprojects_region_to_lcc_and_masks_right_cells(region, monkeypatch, staged):
    from rasterio.warp import transform_geom
    from shapely.geometry import shape
    # the top-left 2x2 cells in LCC metres (inset 10 km), expressed as a lon/lat polygon
    lcc_box = box(10_000, 210_000, 190_000, 390_000)
    monkeypatch.setattr(regions, "region_geometry",
                        lambda name: shape(transform_geom(DAYMET_LCC, "EPSG:4326", lcc_box.__geo_interface__)))
    grid = np.full((4, 4), 1000.0)
    grid[:2, :2] = [[1, 2], [5, 6]]

    def serve(url, dest):
        bands = [grid] if "annttl" in url else [np.full((4, 4), m) for m in range(1, 13)]
        with rasterio.open(dest, "w", driver="GTiff", height=4, width=4, count=len(bands), dtype="float32",
                           crs=DAYMET_LCC, transform=LCC_T) as ds:
            ds.write(np.asarray(bands, dtype="float32"))

    staged(serve)
    assert P.daymet("x", range(2010, 2011))[2010] == pytest.approx(3.5)      # mean of 1, 2, 5, 6
    assert P.daymet("x", range(2010, 2011), "apr_sep")[2010] == pytest.approx(sum(range(4, 10)))


def test_daymet_login_page_raises_earthdata(region, staged):
    staged(lambda url, dest: dest.write_bytes(b"<html>Earthdata Login</html>"))
    with pytest.raises(P.ProductUnavailable, match="Earthdata login required"):
        P.daymet("x", range(2010, 2011))
    assert not list((P.RAW / "daymet").glob("*.nc"))
