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
    for name in ("prism_an", "nclimgrid", "terraclimate", "prism_lt"):
        with pytest.raises(P.ProductUnavailable) as e:
            P.PRODUCTS[name]("x", range(2005, 2006), "annual")
        assert e.value.name == name


def test_registry_names():
    assert sorted(P.PRODUCTS) == ["nclimgrid", "prism_an", "prism_lt", "terraclimate"]
