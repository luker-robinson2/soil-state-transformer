"""precip_homog.run --fixture: offline end-to-end screen finds the injected steps and writes every output."""
import json

from geosoil.precip_homog import run


def test_fixture_run_writes_tables_and_finds_injected_breaks(tmp_path):
    run.main(["--region", "iowa", "--season", "annual", "--fixture", "--out", str(tmp_path)])
    res = json.loads((tmp_path / "iowa_annual.json").read_text())
    p = res["products"]

    assert p["wet_2008"]["significant"] and abs(p["wet_2008"]["break_year"] - 2008) <= 1
    assert p["wet_2008"]["direction"] == "wetter"
    assert p["dry_2005"]["significant"] and abs(p["dry_2005"]["break_year"] - 2005) <= 1
    assert p["dry_2005"]["direction"] == "drier"
    assert not p["clean"]["significant"]
    assert len(res["combinations"]) == 11                      # 4 available inputs, sizes 2-4
    assert set(res["inputs"]["unavailable"]) == {"fixture_offline"}
    assert res["inputs"]["reference"]["n_stations"] == 3 and res["git_commit"]
    for suffix in ("_rmc.png", ".md", "_series.csv"):
        assert (tmp_path / f"iowa_annual{suffix}").stat().st_size > 0
    md = (tmp_path / "iowa_annual.md").read_text()
    assert "## Combinations" in md and "without multiple-testing correction" in md


def test_season_all_runs_both_seasons(tmp_path):
    out = run.main(["--region", "kentucky", "--fixture", "--products", "wet_2008,clean", "--out", str(tmp_path)])
    assert [r["season"] for r in out] == ["annual", "apr_sep"]
    assert len(out[1]["combinations"]) == 1
