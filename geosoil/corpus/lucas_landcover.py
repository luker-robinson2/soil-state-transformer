"""LUCAS land-cover history per point from the harmonised LUCAS tables (2006-2018).

One row per LUCAS point: the LC1 letter group in each survey round, the true survey date
for the soil rounds, and a land-use stratum for the stratified fit. A conversion is
interval-censored: it happened after change_after_round and by change_before_round (both
stored, never a midpoint). 'flip' (a change that changes back) is photo-interpretation
noise and is excluded from fits.

Source: d'Andrimont et al. 2020, Sci Data 7:352. CC-BY 4.0, (c) European Union.

    python -m geosoil.corpus.lucas_landcover
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C
from . import common

LICENSE = "CC-BY-4.0, (c) European Union; d'Andrimont et al. 2020, Sci Data 7:352"
URL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/LUCAS/LUCAS_harmonised/1_table/lucas_harmo_uf_{year}.zip"
ROUNDS = (2006, 2009, 2012, 2015, 2018)
DATE_ROUNDS = (2009, 2015, 2018)
NEEDED = ["point_id", "year", "survey_date", "letter_group", "lc1", "lu1"]
STABLE = {"B": "cropland", "E": "grassland", "C": "woodland"}
DIRECTION = {("C", "B"): "loss", ("E", "B"): "loss", ("B", "E"): "gain", ("B", "C"): "gain"}
COLUMNS = (["point_id"] + [f"lc_{r}" for r in ROUNDS] + [f"survey_date_{r}" for r in DATE_ROUNDS]
           + ["stratum", "change_from", "change_to", "change_after_round", "change_before_round", "direction"])


def read_round(src) -> pd.DataFrame:
    """The NEEDED columns of one harmonised table (path or buffer); raises with the real header."""
    header = list(pd.read_csv(src, nrows=0).columns)
    missing = [c for c in NEEDED if c not in header]
    if missing:
        raise ValueError(f"LUCAS harmonised table missing {missing}; header is {header}")
    if hasattr(src, "seek"):
        src.seek(0)
    return pd.read_csv(src, usecols=NEEDED, dtype={"point_id": str, "letter_group": str}, low_memory=False)


def _classify(rounds: list[int], groups: list[str]) -> tuple:
    """(stratum, change_from, change_to, after, before, direction) for one point's observed rounds."""
    runs = []  # [group, first round, last round]
    for r, g in zip(rounds, groups):
        if runs and runs[-1][0] == g:
            runs[-1][2] = r
        else:
            runs.append([g, r, r])
    if not runs:
        return ("other",) + (None,) * 5
    if len(runs) == 1:
        return (STABLE.get(runs[0][0], "other"),) + (None,) * 5
    labels = [g for g, _, _ in runs]
    if len(set(labels)) < len(labels):
        return ("flip",) + (None,) * 5
    if len(runs) > 2:
        return ("other",) + (None,) * 5
    (a, _, after), (b, before, _) = runs
    return "converted", a, b, after, before, DIRECTION.get((a, b), "other")


def build(obs: pd.DataFrame) -> pd.DataFrame:
    """Per-point frame (COLUMNS) from the concatenated harmonised rows of every round."""
    obs = obs.assign(point_id=obs["point_id"].astype(str), year=obs["year"].astype(int),
                     letter_group=obs["letter_group"].astype("string").str.strip().str.upper(),
                     survey_date=pd.to_datetime(obs["survey_date"], errors="coerce"))
    first = obs.groupby(["point_id", "year"])[["letter_group", "survey_date"]].first()
    lc = first["letter_group"].unstack("year").reindex(columns=list(ROUNDS))
    dates = first["survey_date"].unstack("year").reindex(columns=list(DATE_ROUNDS))
    out = pd.DataFrame({"point_id": lc.index})
    for r in ROUNDS:
        out[f"lc_{r}"] = lc[r].astype(object).where(lc[r].notna(), np.nan).to_numpy()
    for r in DATE_ROUNDS:
        out[f"survey_date_{r}"] = pd.to_datetime(dates[r]).to_numpy()
    rows = []
    for vals in lc.astype(object).to_numpy():
        seen = [(r, g) for r, g in zip(ROUNDS, vals) if isinstance(g, str) and g]
        rows.append(_classify([r for r, _ in seen], [g for _, g in seen]))
    cls = pd.DataFrame(rows, columns=COLUMNS[-6:])
    for c in ("change_after_round", "change_before_round"):
        cls[c] = cls[c].astype("Int64")
    return pd.concat([out, cls], axis=1)[COLUMNS]


def load() -> pd.DataFrame:
    parts = []
    for year in ROUNDS:
        name = f"lucas_harmo_uf_{year}.zip"
        parts.append(read_round(common.fetch(URL.format(year=year), common.RAW / "lucas_landcover" / name)))
    return build(pd.concat(parts, ignore_index=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=C.DATA_PROC / "lucas_landcover.parquet")
    out = ap.parse_args().out
    df = load()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"wrote {len(df)} points to {out}")
    print(df["stratum"].value_counts().to_string())
    conv = df[df["stratum"] == "converted"]
    print(conv["direction"].value_counts().to_string())


if __name__ == "__main__":
    main()
