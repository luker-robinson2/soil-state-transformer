"""precip_homog Diem statistics on synthetic annual series (no network)."""
import numpy as np
import pandas as pd
import pytest

from geosoil.precip_homog import stats as S

YEARS = np.arange(1980, 2025)


def _ref(seed=0):
    return pd.Series(np.random.default_rng(seed).normal(950, 150, len(YEARS)), index=YEARS)


def _product(step=0.0, seed=1):
    noise = np.random.default_rng(seed).normal(0, 20, len(YEARS))
    return _ref() * 1.0 + noise + np.where(YEARS >= 2008, step, 0.0)


def test_step_detected_wetter():
    out = S.split_sample_scan(S.residuals(_product(step=60), _ref()))
    assert 2007 <= out["break_year"] <= 2009
    assert out["direction"] == "wetter" and out["shift_mm"] > 0
    assert out["significant"] and out["p"] < 0.01


def test_no_step_not_significant():
    assert not S.split_sample_scan(S.residuals(_product(step=0), _ref()))["significant"]


def test_candidates_respect_min_seg():
    short = pd.Series(np.r_[np.zeros(3), np.full(18, 50.0)], index=np.arange(1990, 2011))
    out = S.split_sample_scan(short)
    assert out["all_p"] and all(1998 <= y <= 2003 for y in out["all_p"])
    assert 1998 <= out["break_year"] <= 2003
    assert S.split_sample_scan(short.iloc[:15])["break_year"] is None


def test_kendall_theil_trend_and_flat():
    trend = S.kendall_theil(pd.Series(3.0 * YEARS + 100, index=YEARS))
    assert trend["slope_mm_per_decade"] == pytest.approx(30.0)
    assert trend["significant"] and trend["tau"] > 0
    flat = S.kendall_theil(pd.Series(np.random.default_rng(3).normal(900, 50, len(YEARS)), index=YEARS))
    assert not flat["significant"]


def test_residual_mass_of_linear_product_is_zero():
    rm = S.residual_mass(2.5 * _ref() + 40, _ref())
    assert list(rm.index) == list(YEARS)
    assert np.abs(rm).max() < 1e-6


def test_combinations_of_four():
    products = {n: _ref(i) for i, n in enumerate(["prism", "daymet", "chirps", "power"])}
    products["power"] = products["power"].iloc[2:]
    out = S.combinations(products)
    assert len(out) == 6 + 4 + 1
    assert "chirps+daymet+power+prism" in out and "daymet+prism" in out
    assert out["daymet+prism"].index.min() == 1980 and out["chirps+power"].index.min() == 1982
    assert out["daymet+prism"].loc[1990] == pytest.approx((products["daymet"][1990] + products["prism"][1990]) / 2)
