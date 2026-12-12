"""Diem (2026) homogeneity statistics on annual series (index = integer year, values = mm).

    residuals / residual_mass   product ~ reference OLS residuals and their cumulative sum
    split_sample_scan           Mann-Whitney split at every candidate year, smallest p is the break
    kendall_theil               Theil-Sen slope (mm/decade) with a one-tailed Kendall tau test
    combinations                mean series of every 2-, 3- and 4-product combination
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats


def residuals(product: pd.Series, reference: pd.Series) -> pd.Series:
    """product minus its OLS fit on reference (reference is the predictor), common years only."""
    p, r = product.align(reference, join="inner")
    keep = p.notna() & r.notna()
    p, r = p[keep], r[keep]
    slope, intercept = np.polyfit(r.to_numpy(float), p.to_numpy(float), 1)
    return (p - (slope * r + intercept)).sort_index()


def residual_mass(product: pd.Series, reference: pd.Series) -> pd.Series:
    """Diem's residual-mass curve: cumulative sum of the product ~ reference residuals by year."""
    return residuals(product, reference).cumsum()


def split_sample_scan(series: pd.Series, first: int = 1988, last: int = 2017,
                      min_seg: int = 8, alpha: float = 0.01) -> dict:
    """Two-sided Mann-Whitney test of years < y against years >= y for each y in first..last."""
    s = series.dropna().sort_index()
    years = s.index.to_numpy()
    all_p = {}
    for y in range(first, last + 1):
        before, after = s[years < y], s[years >= y]
        if len(before) < min_seg or len(after) < min_seg:
            continue
        all_p[y] = float(stats.mannwhitneyu(after, before, alternative="two-sided").pvalue)
    if not all_p:
        return {"break_year": None, "p": float("nan"), "direction": None, "shift_mm": float("nan"),
                "significant": False, "all_p": all_p}
    y = min(all_p, key=all_p.get)
    shift = float(s[years >= y].median() - s[years < y].median())
    return {"break_year": y, "p": all_p[y], "direction": "wetter" if shift > 0 else "drier",
            "shift_mm": shift, "significant": all_p[y] < alpha, "all_p": all_p}


def kendall_theil(series: pd.Series, alpha: float = 0.01) -> dict:
    """Theil-Sen trend; Kendall's two-sided p halved in the slope's direction (1 - p/2 against it)."""
    s = series.dropna().sort_index()
    x, v = s.index.to_numpy(float), s.to_numpy(float)
    slope, intercept, _, _ = stats.theilslopes(v, x)
    tau, p = stats.kendalltau(x, v)
    p_one = p / 2 if np.sign(tau) == np.sign(slope) and tau != 0 else 1 - p / 2
    return {"slope_mm_per_decade": float(slope * 10), "intercept": float(intercept), "tau": float(tau),
            "p_one_tailed": float(p_one), "significant": bool(p_one < alpha)}


def combinations(products: dict[str, pd.Series], sizes=(2, 3, 4)) -> dict[str, pd.Series]:
    """Mean series of every combination of the given sizes, keys 'a+b' in sorted order, common years."""
    out = {}
    for k in sizes:
        for names in itertools.combinations(sorted(products), k):
            out["+".join(names)] = pd.concat([products[n] for n in names], axis=1, join="inner").dropna().mean(axis=1)
    return out
