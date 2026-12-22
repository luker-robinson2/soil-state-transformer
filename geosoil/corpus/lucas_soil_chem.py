"""LUCAS topsoil 2009/2015 revisit panel from the public OSSL v1.2 files.

A separate panel for revisit (change) analysis, NOT a C1 label source: ossl.py keeps
excluding LUCAS rows from the training corpus. Rows are dataset LUCAS.SSL only
(LUCAS.WOODWELL.SSL is dropped), keyed by the LUCAS POINT_ID in id.dataset.site_ascii_txt.
round is the year of observation.date.begin. The 2009 round's date field is a
dataset-level range (2009-05-01..2012-08-01): the true per-point survey date comes from
the land-cover loader, not from here.

Licence: JRC LUCAS terms via OSSL v1.2 - analysis only, never redistributed.

    python -m geosoil.corpus.lucas_soil_chem
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .. import config as C
from . import common
from .ossl import BASE, FILES

LICENSE = "JRC LUCAS terms via OSSL v1.2 - analysis only, never redistributed"
DATASET = "LUCAS.SSL"
ROUNDS = (2009, 2015)
# analyte -> (OSSL column, unit)
ANALYTES = {
    "oc": ("oc_usda.c729_w.pct", "%"),
    "ph_h2o": ("ph.h2o_usda.a268_index", "pH"),
    "ph_cacl2": ("ph.cacl2_usda.a481_index", "pH"),
    "p": ("p.ext_usda.a274_mg.kg", "mg/kg"),
    "k": ("k.ext_usda.a725_cmolc.kg", "cmolc/kg"),
    "n": ("n.tot_usda.a623_w.pct", "%"),
    "caco3": ("caco3_usda.a54_w.pct", "%"),
}
COLUMNS = ["point_id", "round", "analyte", "value", "unit", "lon", "lat", "source_col"]


def build(site: pd.DataFrame, lab: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Long panel (COLUMNS) plus a report with the duplicate-layer count per round."""
    site = site[site["dataset.code_ascii_txt"].astype(str) == DATASET]
    df = site.merge(lab.drop(columns=["dataset.code_ascii_txt"], errors="ignore"),
                    on="id.layer_uuid_txt", how="inner")
    df = df.assign(point_id=df["id.dataset.site_ascii_txt"].astype(str),
                   round=pd.to_datetime(df["observation.date.begin_iso.8601_yyyy.mm.dd"],
                                        errors="coerce").dt.year)
    df = df[df["round"].isin(ROUNDS)]
    dup = df.duplicated(["point_id", "round"])
    report = {"rows_in": len(df),
              "duplicate_layers": {int(r): int(n) for r, n in dup.groupby(df["round"]).sum().items()}}
    df = df[~dup]
    parts = []
    for analyte, (col, unit) in ANALYTES.items():
        if col not in df:
            continue
        parts.append(pd.DataFrame({
            "point_id": df["point_id"], "round": df["round"].astype(int), "analyte": analyte,
            "value": common.num(df[col]), "unit": unit,
            "lon": common.num(df["longitude.point_wgs84_dd"]),
            "lat": common.num(df["latitude.point_wgs84_dd"]), "source_col": col,
        }))
    panel = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
    panel = panel.dropna(subset=["value"]).reset_index(drop=True)
    report["rows_out"] = len(panel)
    return panel, report


def pairs(panel: pd.DataFrame, analyte: str) -> pd.DataFrame:
    """Wide frame point_id, v2009, v2015 for points with the analyte in both rounds."""
    w = (panel[panel["analyte"] == analyte]
         .pivot_table(index="point_id", columns="round", values="value", aggfunc="first")
         .reindex(columns=list(ROUNDS)).dropna())
    w.columns = [f"v{r}" for r in w.columns]
    return w.reset_index()


def load() -> tuple[pd.DataFrame, dict]:
    paths = {k: common.fetch(f"{BASE}/{f}", common.RAW / "ossl" / f) for k, f in FILES.items()}
    return build(pd.read_csv(paths["site"], low_memory=False), pd.read_csv(paths["lab"], low_memory=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=C.DATA_PROC / "lucas_chem_panel.parquet")
    out = ap.parse_args().out
    panel, report = load()
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, index=False)
    print(f"wrote {len(panel)} rows to {out}; duplicate layers per round: {report['duplicate_layers']}")
    for analyte in ANALYTES:
        print(f"{analyte}: {len(pairs(panel, analyte))} points in both rounds")


if __name__ == "__main__":
    main()
