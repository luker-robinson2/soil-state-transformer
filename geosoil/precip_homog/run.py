"""Run the Diem (2026) homogeneity screen: break, trend and combination tables plus residual-mass figures.

    python -m geosoil.precip_homog.run --region cornbelt_core --season annual \
        [--products a,b,...] [--years 1980-2024] [--out DIR] [--fixture]

--region all loops over every region in REGIONS; --season all (default) runs annual and apr_sep.
Per region x season it writes <region>_<season>.json, _series.csv, _rmc.png and .md into --out.
--fixture swaps every fetcher and the reference for deterministic synthetic series (offline).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C
from ..features.shards import code_version
from . import products as P
from . import reference, stats
from .regions import REGIONS

ALPHA = 0.01
FIRST, LAST = 1988, 2017                       # candidate break years (split_sample_scan defaults)
OUT = C.RESULTS / "precip_homog"


def _fixture(years: range):
    """Synthetic reference + products: +5% step in 2008, -4% step in 2005, two clean, one unavailable."""
    yrs = np.array(list(years))
    ref = pd.Series(900 + np.random.default_rng(0).normal(0, 80, len(yrs)), index=yrs, name="prcp_mm")

    def product(seed, step_year=None, frac=0.0):
        def fetch(region, years, season):
            step = 1 + (frac * (yrs >= step_year) if step_year else 0)
            noise = np.random.default_rng(seed).normal(0, 8, len(yrs))
            scale = 1.0 if season == "annual" else 0.55
            return (ref * step + noise) * scale
        return fetch

    def unavailable(region, years, season):
        raise P.ProductUnavailable("fixture_offline", "synthetic: source unreachable")

    prods = {"wet_2008": product(1, 2008, 0.05), "dry_2005": product(2, 2005, -0.04),
             "clean": product(3), "clean_b": product(4), "fixture_offline": unavailable}

    def ref_fn(region, season):
        return ref * (1.0 if season == "annual" else 0.55), {"n_stations": 3, "ids": ["FIX1", "FIX2", "FIX3"]}
    return ref_fn, prods


def _table(header: list[str], rows: list[list]) -> str:
    fmt = lambda v: f"{v:.3g}" if isinstance(v, float) else ("" if v is None else str(v))
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows])


def screen(region: str, season: str, names: list[str], years: range, out: Path, ref_fn, fetchers) -> dict:
    ref, meta = ref_fn(region, season)
    ref = ref[(ref.index >= years.start) & (ref.index < years.stop)]
    series, unavailable = {}, {}
    for n in names:
        try:
            series[n] = fetchers[n](region, years, season)
        except P.ProductUnavailable as e:
            unavailable[n] = e.reason

    ref_trend = stats.kendall_theil(ref, ALPHA)
    per_product, rmc = {}, {}
    for n, s in series.items():
        rmc[n] = stats.residual_mass(s, ref)
        brk = stats.split_sample_scan(stats.residuals(s, ref), FIRST, LAST, alpha=ALPHA)
        tr = stats.kendall_theil(s, ALPHA)
        per_product[n] = {k: brk[k] for k in ("break_year", "p", "direction", "shift_mm", "significant")} | {
            "slope_mm_per_decade": tr["slope_mm_per_decade"], "tau": tr["tau"], "p_trend": tr["p_one_tailed"],
            "trend_significant": tr["significant"]}
    rs = ref_trend["slope_mm_per_decade"]
    per_combo = {}
    for k, s in stats.combinations(series).items():
        tr = stats.kendall_theil(s, ALPHA)
        per_combo[k] = {"slope_mm_per_decade": tr["slope_mm_per_decade"], "significant": tr["significant"],
                        "rel_diff_vs_reference": abs(tr["slope_mm_per_decade"] - rs) / abs(rs) if rs else None}

    stem = out / f"{region}_{season}"
    result = {"region": region, "season": season, "git_commit": code_version(),
              "inputs": {"years": [years.start, years.stop - 1], "products": names, "unavailable": unavailable,
                         "reference": meta, "alpha": ALPHA, "candidate_years": [FIRST, LAST]},
              "reference_trend": ref_trend, "products": per_product, "combinations": per_combo}
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2))
    pd.DataFrame({"reference": ref, **series}).rename_axis("year").to_csv(f"{stem}_series.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    for n, curve in rmc.items():
        (line,) = ax.plot(curve.index, curve.to_numpy(), label=n)
        if per_product[n]["significant"]:
            ax.axvline(per_product[n]["break_year"], color=line.get_color(), ls="--", lw=1)
    ax.axhline(0, color="grey", lw=0.5)
    ax.set(xlabel="year", ylabel="residual mass (mm)", title=f"{region} {season}: residual mass vs reference")
    ax.legend(fontsize=8)
    fig.savefig(f"{stem}_rmc.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    combos = sorted(per_combo.items(), key=lambda kv: np.inf if kv[1]["rel_diff_vs_reference"] is None
                    else kv[1]["rel_diff_vs_reference"])
    md = [f"# {region} {season} ({years.start}-{years.stop - 1})", "",
          f"Reference: {meta['n_stations']} COOP stations; trend {rs:.3g} mm/decade "
          f"(p={ref_trend['p_one_tailed']:.3g}). Unavailable: "
          + (", ".join(f"{k} ({v})" for k, v in unavailable.items()) or "none"), "", "## Breaks", "",
          _table(["product", "break_year", "p", "direction", "shift_mm", "significant"],
                 [[n, d["break_year"], d["p"], d["direction"], d["shift_mm"], d["significant"]]
                  for n, d in per_product.items()]), "", "## Trends", "",
          _table(["series", "slope_mm_per_decade", "tau", "p_trend", "significant"],
                 [["reference", rs, ref_trend["tau"], ref_trend["p_one_tailed"], ref_trend["significant"]]]
                 + [[n, d["slope_mm_per_decade"], d["tau"], d["p_trend"], d["trend_significant"]]
                    for n, d in per_product.items()]), "", "## Combinations (closest to reference first)", "",
          _table(["combination", "slope_mm_per_decade", "significant", "rel_diff_vs_reference"],
                 [[k, d["slope_mm_per_decade"], d["significant"], d["rel_diff_vs_reference"]] for k, d in combos]),
          "", f"{len(per_product)} break tests and {len(per_product) + len(per_combo) + 1} trend tests "
          f"(product x region) were run at alpha={ALPHA} without multiple-testing correction.", ""]
    stem.with_suffix(".md").write_text("\n".join(md))
    return result


def main(argv=None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--region", required=True, choices=[*REGIONS, "all"])
    ap.add_argument("--season", default="all", choices=[*reference.SEASONS, "all"])
    ap.add_argument("--products", help="comma-separated subset (default: every product)")
    ap.add_argument("--years", default=f"{reference.START}-{reference.END}")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--fixture", action="store_true", help="synthetic offline series instead of real data")
    a = ap.parse_args(argv)

    first, last = (int(v) for v in a.years.split("-"))
    years = range(first, last + 1)
    ref_fn, fetchers = (_fixture(years) if a.fixture
                        else (lambda region, season: reference.reference_series(region, season), P.PRODUCTS))
    names = a.products.split(",") if a.products else list(fetchers)
    if unknown := set(names) - set(fetchers):
        ap.error(f"unknown products: {sorted(unknown)}")
    a.out.mkdir(parents=True, exist_ok=True)
    regions = list(REGIONS) if a.region == "all" else [a.region]
    seasons = list(reference.SEASONS) if a.season == "all" else [a.season]
    return [screen(r, s, names, years, a.out, ref_fn, fetchers) for r in regions for s in seasons]


if __name__ == "__main__":
    main()
