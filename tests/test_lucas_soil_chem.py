"""LUCAS 2009/2015 revisit panel from OSSL: tiny in-memory fixture, no network."""
import numpy as np
import pandas as pd

from geosoil.corpus import lucas_soil_chem as L

DATE = "observation.date.begin_iso.8601_yyyy.mm.dd"


def _fixture():
    rows = [  # layer, dataset, point, date
        ("a1", "LUCAS.SSL", "100", "2009-05-01"),
        ("a2", "LUCAS.SSL", "100", "2015-03-10"),
        ("b1", "LUCAS.SSL", "200", "2009-05-01"),
        ("b1dup", "LUCAS.SSL", "200", "2009-05-01"),  # second layer, same point and round
        ("c2", "LUCAS.SSL", "300", "2015-06-01"),     # 2015 only
        ("w1", "LUCAS.WOODWELL.SSL", "100", "2009-05-01"),
        ("k1", "KSSL.SSL", "100", "2015-01-01"),
    ]
    site = pd.DataFrame({
        "id.layer_uuid_txt": [r[0] for r in rows], "dataset.code_ascii_txt": [r[1] for r in rows],
        "id.dataset.site_ascii_txt": [r[2] for r in rows], DATE: [r[3] for r in rows],
        "longitude.point_wgs84_dd": 10.0, "latitude.point_wgs84_dd": 50.0,
    })
    n = len(rows)
    lab = pd.DataFrame({
        "id.layer_uuid_txt": site["id.layer_uuid_txt"],
        "dataset.code_ascii_txt": site["dataset.code_ascii_txt"],
        "oc_usda.c729_w.pct": [1.0, 1.2, 2.0, 9.9, 3.0, 5.0, 5.0],
        "ph.h2o_usda.a268_index": [6.0, 6.1, np.nan, 7.0, 6.5, 5.0, 5.0],
        "ph.cacl2_usda.a481_index": 5.5,
        "p.ext_usda.a274_mg.kg": 20.0,
        "k.ext_usda.a725_cmolc.kg": 0.4,
        "n.tot_usda.a623_w.pct": 0.1,
        "caco3_usda.a54_w.pct": [np.nan] * n,
    })
    return site, lab


def test_keeps_lucas_ssl_only_and_maps_units():
    panel, report = L.build(*_fixture())
    assert list(panel.columns) == L.COLUMNS
    assert set(panel["point_id"]) == {"100", "200", "300"}
    assert 5.0 not in set(panel.loc[panel["analyte"] == "oc", "value"])  # WOODWELL and KSSL dropped
    assert set(panel["round"]) == {2009, 2015}
    units = panel.groupby("analyte")["unit"].first().to_dict()
    assert units == {"oc": "%", "ph_h2o": "pH", "ph_cacl2": "pH", "p": "mg/kg", "k": "cmolc/kg", "n": "%"}
    assert "caco3" not in units  # all NaN, dropped
    k = panel[panel["analyte"] == "k"].iloc[0]
    assert k["source_col"] == "k.ext_usda.a725_cmolc.kg" and k["value"] == 0.4
    assert report["duplicate_layers"] == {2009: 1, 2015: 0}
    # first layer kept for the duplicated point; its NaN pH is dropped, not filled from the duplicate
    p200 = panel[panel["point_id"] == "200"]
    assert p200.loc[p200["analyte"] == "oc", "value"].tolist() == [2.0]
    assert "ph_h2o" not in set(p200["analyte"])


def test_pairs_only_points_in_both_rounds():
    panel, _ = L.build(*_fixture())
    oc = L.pairs(panel, "oc")
    assert list(oc.columns) == ["point_id", "v2009", "v2015"]
    assert oc.to_dict("records") == [{"point_id": "100", "v2009": 1.0, "v2015": 1.2}]
    assert L.pairs(panel, "caco3").empty
