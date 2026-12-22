"""LUCAS land-cover strata and conversions: tiny in-memory fixture, no network."""
import io

import pandas as pd
import pytest

from geosoil.corpus import lucas_landcover as L

POINTS = {  # point -> letter group per round (None = not surveyed that round)
    "1": ["B", "B", "B", "B", "B"],
    "2": ["E", None, "E", "E", "E"],
    "3": ["C", "C", "C", "C", "C"],
    "4": ["E", "E", "B", "B", "B"],          # grassland -> cropland after 2009, by 2012
    "5": ["A", "B", "A", "A", "A"],          # changes back: flip
    "6": ["B", None, None, "C", None],       # gap rounds skipped: change after 2006, by 2015
    "7": [None, "B", None, None, "B"],       # missing rounds are not a change
    "8": ["A", "B", "C", "C", "C"],          # two changes, no return
    "9": ["G", "G", "G", "G", "G"],
}


def _obs():
    rows = [{"point_id": p, "year": y, "survey_date": f"{y}-06-1{i % 9}", "letter_group": g,
             "lc1": f"{g}11", "lu1": "U111"}
            for i, (p, gs) in enumerate(POINTS.items()) for y, g in zip(L.ROUNDS, gs) if g]
    return pd.DataFrame(rows)


def test_strata_and_conversions():
    df = L.build(_obs()).set_index("point_id")
    assert list(df.reset_index().columns) == L.COLUMNS
    assert df["stratum"].to_dict() == {"1": "cropland", "2": "grassland", "3": "woodland",
                                       "4": "converted", "5": "flip", "6": "converted",
                                       "7": "cropland", "8": "other", "9": "other"}
    c = df.loc["4"]
    assert (c["change_from"], c["change_to"], c["direction"]) == ("E", "B", "loss")
    assert (c["change_after_round"], c["change_before_round"]) == (2009, 2012)
    c = df.loc["6"]
    assert (c["change_from"], c["change_to"], c["direction"]) == ("B", "C", "gain")
    assert (c["change_after_round"], c["change_before_round"]) == (2006, 2015)
    assert df.loc[["1", "5", "8"], "change_after_round"].isna().all()
    assert df.loc[["1", "5", "8"], "direction"].isna().all()
    assert pd.isna(df.loc["2", "lc_2009"]) and df.loc["2", "lc_2012"] == "E"


def test_survey_dates_are_datetime():
    df = L.build(_obs()).set_index("point_id")
    for r in L.DATE_ROUNDS:
        assert pd.api.types.is_datetime64_any_dtype(df[f"survey_date_{r}"])
    assert df.loc["1", "survey_date_2015"] == pd.Timestamp("2015-06-10")
    assert pd.isna(df.loc["6", "survey_date_2009"])


def test_read_round_keeps_needed_columns_and_fails_loudly():
    csv = _obs().assign(extra=1).to_csv(index=False)
    got = L.read_round(io.StringIO(csv))
    assert list(got.columns) == L.NEEDED and got["point_id"].iloc[0] == "1"
    with pytest.raises(ValueError, match=r"missing \['letter_group'\].*header is \['point_id'"):
        L.read_round(io.StringIO(_obs().drop(columns="letter_group").to_csv(index=False)))
