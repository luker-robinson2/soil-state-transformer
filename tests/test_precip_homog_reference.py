"""precip_homog GHCN-Daily reference: offline, every fetch served from fixtures."""
import pandas as pd
import pytest
from shapely.geometry import box

from geosoil.precip_homog import reference as R
from geosoil.precip_homog import regions


def _station(sid, lat, lon, st="IA"):
    return f"{sid:<11} {lat:8.4f} {lon:9.4f} {300.0:6.1f} {st:2} {'TEST ' + sid:<30}"


def _inv(sid, lat, lon, first, last, el="PRCP"):
    return f"{sid:<11} {lat:8.4f} {lon:9.4f} {el:4} {first:4d} {last:4d}"


def _csv(path, start, end, mm=1.0, drop=lambda d: False, qflag=lambda d: False, header=True):
    days = [d for d in pd.date_range(start, end) if not drop(d)]
    df = pd.DataFrame({"ID": "USC00000001", "DATE": [d.strftime("%Y%m%d") for d in days],
                       "ELEMENT": "PRCP", "DATA_VALUE": int(mm * 10), "M_FLAG": "",
                       "Q_FLAG": ["X" if qflag(d) else "" for d in days], "S_FLAG": "7", "OBS_TIME": "0700"})
    df.to_csv(path, index=False, header=header)
    return path


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """Serve GHCN files from tmp_path; region is a hand-built box, so no Census download."""
    src = tmp_path / "src"
    src.mkdir()
    served = []

    def fake_fetch(url, dest):
        served.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((src / url.rsplit("/", 1)[-1]).read_bytes())
        return dest

    monkeypatch.setattr(regions, "fetch", fake_fetch)
    monkeypatch.setattr(regions, "region_geometry", lambda name: box(-100, 35, -80, 45))
    monkeypatch.setattr(R, "GHCND", tmp_path / "cache")
    return src, served


def test_qflag_rows_dropped(tmp_path):
    # Jan 2000: 30 clean days of 1 mm plus one Q-flagged day, which must not count
    p = _csv(tmp_path / "s.csv", "2000-01-01", "2000-01-31", qflag=lambda d: d.day == 15)
    m = R.monthly_totals(p)
    assert m[pd.Period("2000-01", "M")] == pytest.approx(30.0)


def test_month_needs_90pct_of_days(tmp_path):
    # Jan has 25/31 days (invalid); Feb 2001 has 26/28 (93%, valid)
    p = _csv(tmp_path / "s.csv", "2001-01-01", "2001-02-28",
             drop=lambda d: (d.month == 1 and d.day > 25) or (d.month == 2 and d.day > 26), header=False)
    m = R.monthly_totals(p)
    assert pd.Period("2001-01", "M") not in m.index
    assert m[pd.Period("2001-02", "M")] == pytest.approx(26.0)


def test_apr_sep_sums_only_apr_sep_and_years_need_all_months():
    idx = pd.period_range("2000-01", "2001-12", freq="M")
    m = pd.Series(idx.month.astype(float), index=idx).drop(pd.Period("2001-01", "M"))
    annual, apr_sep = R.annual_series(m, "annual"), R.annual_series(m, "apr_sep")
    assert annual.to_dict() == {2000: 78.0}            # 2001 lacks January
    assert apr_sep.to_dict() == {2000: 39.0, 2001: 39.0}


def test_candidates_need_coop_inside_region_and_full_prcp_inventory(offline):
    src, _ = offline
    (src / "ghcnd-stations.txt").write_text("\n".join([
        _station("USC00000001", 41.0, -93.0), _station("USC00000002", 41.0, -93.5),
        _station("USW00000003", 41.0, -94.0), _station("USC00000004", 41.0, -70.0)]) + "\n")
    (src / "ghcnd-inventory.txt").write_text("\n".join([
        _inv("USC00000001", 41.0, -93.0, 1950, 2024), _inv("USC00000001", 41.0, -93.0, 1950, 2024, "TMAX"),
        _inv("USC00000002", 41.0, -93.5, 1990, 2024), _inv("USW00000003", 41.0, -94.0, 1950, 2024),
        _inv("USC00000004", 41.0, -70.0, 1950, 2024)]) + "\n")
    assert R.candidate_stations("iowa")["id"].tolist() == ["USC00000001"]


def test_completeness_filter_and_mean_of_present_stations(offline):
    src, served = offline
    ids = ["USC00000001", "USC00000002", "USC00000003"]
    (src / "ghcnd-stations.txt").write_text("\n".join(_station(s, 41.0, -93.0) for s in ids) + "\n")
    (src / "ghcnd-inventory.txt").write_text("\n".join(_inv(s, 41.0, -93.0, 1970, 2024) for s in ids) + "\n")
    _csv(src / f"{ids[0]}.csv", "1980-01-01", "2024-12-31", mm=1.0)                       # full record
    _csv(src / f"{ids[1]}.csv", "1980-01-01", "2024-12-31", drop=lambda d: d.year in range(1990, 1995))
    _csv(src / f"{ids[2]}.csv", "1980-01-01", "2024-12-31", mm=3.0, drop=lambda d: d.year in (2000, 2001))
    # 40/45 years < 95% drops station 2; 43/45 keeps station 3
    assert R.select_reference("cornbelt_core") == [ids[0], ids[2]]
    series, meta = R.reference_series("cornbelt_core", "annual")
    assert meta == {"n_stations": 2, "ids": [ids[0], ids[2]]}
    assert series[1999] == pytest.approx(2.0 * 365)     # both present: mean of 1 and 3 mm/day
    assert series[2000] == pytest.approx(366.0)         # station 3 absent: station 1 alone
    assert series.index.min() == 1980 and series.index.max() == 2024
    assert all(u.startswith(R.BASE) for u in served)
