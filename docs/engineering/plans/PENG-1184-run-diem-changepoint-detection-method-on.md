# PENG-1184: Run Diem changepoint-detection method on Corn Belt gridded precipitation products

Plan `peng-1184-5c519`, approved 2026-12-12 by Luke in the Plan Inbox. Linear: https://linear.app/aiterra-ag/issue/PENG-1184/run-diem-changepoint-detection-method-on-corn-belt-gridded. Built by luke-harness; this file is its record.

**Status:** approved; 5 of 7 items done.

Item statuses: `done` = built and its PR opened (the PR column says whether it merged, as GitHub showed it when this file was written); `queued`, `building`, `waiting`, `parked` = not built yet; `dropped` = not built, by decision.

## Summary

Builds Diem's 2026 changepoint test into GeoSoil as a small tested module. It checks the method against his Southeast results first, then runs it on eight rainfall products for Iowa, Illinois, Indiana, Ohio and Kentucky. You get a findings note on which products jump, when and in which direction, and a short note on whether any GeoSoil or Soilmetrix feature needs to change. Five code tickets in GeoSoil (about 1,300 lines, no new dependencies) and two written worker jobs; no staging access and nothing deployed.

## Luke's decisions

- Which region should the screen cover?: **Each of IA, IL, IN, OH, plus pooled core, plus Kentucky**
- Which precipitation products should be screened?: **Diem's six plus CHIRPS and NASA POWER**
- Annual totals only, or annual plus April-September?: **Annual plus April-September in the same run**
- Where should the data pull and run happen?: **On the PC as a worker job**

## Items

| # | Item | Status | PR |
|---|---|---|---|
| 1 | precip_homog: Diem changepoint statistics core (residual-mass, Mann-Whitney scan, Kendall-Theil) | done | https://github.com/luker-robinson2/soil-state-transformer/pull/6 (open, not merged) |
| 2 | precip_homog: region masks and GHCN-Daily COOP reference series | done | https://github.com/luker-robinson2/soil-state-transformer/pull/6 (open, not merged) |
| 3 | precip_homog: product fetchers A (PRISM AN, PRISM LT, nClimGrid, TerraClimate) as regional area-means | done | https://github.com/luker-robinson2/soil-state-transformer/pull/6 (open, not merged) |
| 4 | precip_homog: product fetchers B (Daymet, gridMET, CHIRPS, NASA POWER) | done | https://github.com/luker-robinson2/soil-state-transformer/pull/6 (open, not merged) |
| 5 | precip_homog: run CLI producing break, trend and combination tables plus residual-mass figures | done | https://github.com/luker-robinson2/soil-state-transformer/pull/6 (open, not merged) |
| 6 | Replicate Diem's SE-US result, then run the Corn Belt screen and write the findings note | waiting |  |
| 7 | Decision note: what Corn Belt precipitation breaks mean for GeoSoil and Soilmetrix features | waiting |  |

## Item details

<details><summary>1. precip_homog: Diem changepoint statistics core (residual-mass, Mann-Whitney scan, Kendall-Theil)</summary>

**Luke's decisions for this plan (they override anything below that disagrees):**
- Which region should the screen cover?: **Each of IA, IL, IN, OH, plus pooled core, plus Kentucky**
- Which precipitation products should be screened?: **Diem's six plus CHIRPS and NASA POWER**
- Annual totals only, or annual plus April-September?: **Annual plus April-September in the same run**
- Where should the data pull and run happen?: **On the PC as a worker job**

---

Repo luker-robinson2/soil-state-transformer (GeoSoil), base branch main. Context: Diem, J.E. (2026) 'Temporal inhomogeneities in high-resolution gridded precipitation products for the southeastern United States', HESS 30(7):1999, showed gauge-network changes (CoCoRaHS growth reads 1-5% high -> Daymet/PRISM-AN wetting steps; ASOS tipping buckets undercatch 2-10% -> nClimGrid/PRISM-LT drying steps; TerraClimate/gridMET reprocessing steps) create artificial discontinuities, ~80% in 2002-2018. PENG-1184 repeats his method for the Corn Belt. All code lives in a new subpackage geosoil/precip_homog/ (create geosoil/precip_homog/__init__.py if it does not exist yet; keep it empty or a one-line docstring). Problem: no changepoint/homogeneity statistics exist in the repo. Add geosoil/precip_homog/stats.py with pure functions on numpy/pandas annual series (index = integer year, values = mm):
1. residual_mass(product: pd.Series, reference: pd.Series) -> pd.Series: align on common years, fit OLS product ~ reference (reference is the predictor), return the cumulative sum of residuals by year (Diem's residual-mass curve).
2. split_sample_scan(series, first=1988, last=2017, min_seg=8, alpha=0.01) -> dict with keys break_year, p, direction ('wetter'|'drier' = sign of median(after) - median(before)), shift_mm (difference of medians), significant (p < alpha), all_p (dict year->p). For each candidate year y the groups are years < y and years >= y; skip y if either group has fewer than min_seg values; test with scipy.stats.mannwhitneyu two-sided; the break is the candidate with the smallest p. Apply it to the product-minus-fitted-reference residuals (expose a helper residuals(product, reference)).
3. kendall_theil(series, alpha=0.01) -> dict slope_mm_per_decade (scipy.stats.theilslopes slope x 10), intercept, tau, p_one_tailed (scipy.stats.kendalltau two-sided p halved when tau has the tested sign, i.e. p_one = p/2 in the direction of the slope), significant.
4. combinations(products: dict[str, pd.Series], sizes=(2,3,4)) -> dict[str, pd.Series] mean series for every combination, keys joined with '+' in sorted order, common years only.
Tests in tests/test_precip_homog_stats.py using synthetic series only (no network): (a) a 45-year series 1980-2024 = reference*1.0 + noise(sd 20mm, fixed seed) + a +60mm step from 2008 is detected with break_year in 2007..2009, direction 'wetter', significant; (b) a series with no step is not significant at 0.01 for a fixed seed; (c) candidates closer than 8 years to either end are never returned; (d) kendall_theil on a linear 3 mm/yr series returns ~30 mm/decade and significant, on a flat series not significant; (e) residual_mass of product == a*reference + b ends near 0 everywhere; (f) combinations of 4 inputs yields 6+4+1 = 11 keys. Acceptance: `.venv/bin/python -m pytest -q tests` passes. Small diff, no new dependencies (scipy, numpy, pandas already in requirements).

Item 1 of approved plan `peng-1184-5c519` on PENG-1184.

--- Stranded work rescued 2026-12-12: 0 changed/untracked file(s), 1 unpushed commit(s) on luke/peng-1184-precip-homog-region-masks-and-ghcn-daily with no live owner. It is saved at refs/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b (bundle /home/luke/.local/state/luke-harness/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b.bundle). Finish it from there (git checkout refs/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b -- .), or close it with a reason. ---

</details>

<details><summary>2. precip_homog: region masks and GHCN-Daily COOP reference series</summary>

**Luke's decisions for this plan (they override anything below that disagrees):**
- Which region should the screen cover?: **Each of IA, IL, IN, OH, plus pooled core, plus Kentucky**
- Which precipitation products should be screened?: **Diem's six plus CHIRPS and NASA POWER**
- Annual totals only, or annual plus April-September?: **Annual plus April-September in the same run**
- Where should the data pull and run happen?: **On the PC as a worker job**

---

Repo luker-robinson2/soil-state-transformer (GeoSoil), base branch main. Context: Diem, J.E. (2026) 'Temporal inhomogeneities in high-resolution gridded precipitation products for the southeastern United States', HESS 30(7):1999, showed gauge-network changes (CoCoRaHS growth reads 1-5% high -> Daymet/PRISM-AN wetting steps; ASOS tipping buckets undercatch 2-10% -> nClimGrid/PRISM-LT drying steps; TerraClimate/gridMET reprocessing steps) create artificial discontinuities, ~80% in 2002-2018. PENG-1184 repeats his method for the Corn Belt. All code lives in a new subpackage geosoil/precip_homog/ (create geosoil/precip_homog/__init__.py if it does not exist yet; keep it empty or a one-line docstring). Problem: the method needs (a) named regions and (b) a fixed long-record gauge reference like Diem's 120 COOP gauges. Add:
geosoil/precip_homog/regions.py: REGIONS dict name -> list of state postal codes: 'IA','IL','IN','OH','KY' each alone (keys 'iowa','illinois','indiana','ohio','kentucky'), 'cornbelt_core' = IA+IL+IN+OH. region_geometry(name) -> shapely (multi)polygon in EPSG:4326, built from the US Census 1:20m cartographic state boundary file https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip staged once into data/raw/precip_homog/census/ (follow how geosoil/features/rasters.py / geosoil/corpus/common.py stage files: download once, keep it, reuse; read with geopandas). region_bbox(name) -> (west, south, east, north).
geosoil/precip_homog/reference.py using NOAA GHCN-Daily open data, no login: station list https://noaa-ghcn-pds.s3.amazonaws.com/ghcnd-stations.txt and inventory https://noaa-ghcn-pds.s3.amazonaws.com/ghcnd-inventory.txt (fixed-width; parse with pandas.read_fwf per the GHCN-D readme column specs), per-station CSV https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/<ID>.csv (columns ID,DATE,ELEMENT,DATA_VALUE,M_FLAG,Q_FLAG,S_FLAG,OBS_TIME; PRCP in tenths of mm). Functions: candidate_stations(region) -> COOP stations (ID starting 'USC') inside region_geometry whose inventory PRCP covers 1980-2024; monthly_totals(station_csv) -> monthly mm, dropping values with a non-empty Q_FLAG, a month counts only if >= 90% of its days are present; annual_series(monthly, season='annual'|'apr_sep') -> yearly sums, a year counts only if all its months (12 or 6) are valid; select_reference(region, min_complete=0.95) keeps stations with valid years >= 95% of 1980-2024 and returns their ids; reference_series(region, season) -> regional mean of the selected stations' annual series (mean of stations present that year) plus metadata (n_stations, ids). Cache downloaded station CSVs under data/raw/precip_homog/ghcnd/. Every network call goes through one small fetch helper so tests can monkeypatch it.
Tests tests/test_precip_homog_reference.py, offline only: tiny fixture text for stations/inventory and a synthetic by-station CSV written in tmp_path; check Q_FLAG rows are dropped, a month with 25/31 days is invalid, apr_sep sums only Apr-Sep, the completeness filter drops a station missing 5 of 45 years, region membership uses a hand-built polygon (monkeypatch region_geometry) so no Census download happens in tests. Acceptance: pytest passes with the network disabled. Small diff, no new dependencies (pandas, geopandas, shapely via geopandas already present).

Item 2 of approved plan `peng-1184-5c519` on PENG-1184.

</details>

<details><summary>3. precip_homog: product fetchers A (PRISM AN, PRISM LT, nClimGrid, TerraClimate) as regional area-means</summary>

**Luke's decisions for this plan (they override anything below that disagrees):**
- Which region should the screen cover?: **Each of IA, IL, IN, OH, plus pooled core, plus Kentucky**
- Which precipitation products should be screened?: **Diem's six plus CHIRPS and NASA POWER**
- Annual totals only, or annual plus April-September?: **Annual plus April-September in the same run**
- Where should the data pull and run happen?: **On the PC as a worker job**

---

Repo luker-robinson2/soil-state-transformer (GeoSoil), base branch main. Context: Diem, J.E. (2026) 'Temporal inhomogeneities in high-resolution gridded precipitation products for the southeastern United States', HESS 30(7):1999, showed gauge-network changes (CoCoRaHS growth reads 1-5% high -> Daymet/PRISM-AN wetting steps; ASOS tipping buckets undercatch 2-10% -> nClimGrid/PRISM-LT drying steps; TerraClimate/gridMET reprocessing steps) create artificial discontinuities, ~80% in 2002-2018. PENG-1184 repeats his method for the Corn Belt. All code lives in a new subpackage geosoil/precip_homog/ (create geosoil/precip_homog/__init__.py if it does not exist yet; keep it empty or a one-line docstring). Needs geosoil/precip_homog/regions.py (region_geometry, region_bbox) from the earlier ticket. Problem: each gridded product must be turned into one regional area-mean precipitation series per year (mm) over EVERY grid cell inside the region polygon (not at gauge cells: gauges are product inputs and would damp the step). Add geosoil/precip_homog/products.py with a registry PRODUCTS: name -> fetcher(region: str, years: range, season: 'annual'|'apr_sep') -> pd.Series (index year, mm), and a shared area_mean(raster_path or array+transform, geometry) helper using rasterio.mask / rasterio.features.geometry_mask with cell-area weighting by cos(latitude) for geographic grids. Raw files stage into data/raw/precip_homog/<product>/ and are reused on later calls. A fetcher that cannot reach its source raises ProductUnavailable(name, reason); callers record it and continue.
Products in this ticket (all open, no login):
- prism_an: PRISM AN monthly/annual 4 km grids from the NACSE web service, e.g. https://services.nacse.org/prism/data/public/4km/ppt/<YYYY> (annual) and .../ppt/<YYYYMM> (monthly), zip containing BIL or COG; read the zip member with rasterio (GDAL /vsizip/). Check https://prism.oregonstate.edu/downloads/ for the current URL scheme first; PRISM changed its free service in 2025.
- prism_lt: PRISM LT (long-term, stable-station) monthly series if PRISM still publishes it openly; if not, the fetcher raises ProductUnavailable with the reason and the docstring says so.
- nclimgrid: NOAA nClimGrid monthly precipitation, https://www.ncei.noaa.gov/data/nclimgrid-monthly/access/ (per-year or single NetCDF prcp files); read with rasterio's NETCDF driver, subset to region_bbox before masking.
- terraclimate: TerraClimate per-year monthly files http://thredds.northwestknowledge.net:8080/thredds/fileServer/TERRACLIMATE_ALL/data/TerraClimate_ppt_<YYYY>.nc (or the THREDDS NetCDF Subset Service with the region bbox to avoid full-globe downloads); the repo already reads TerraClimate climatology this way in geosoil/features/climate.py.
Annual = sum of 12 monthly grids (or the provider's annual grid); apr_sep = sum of months 4-9. Each fetcher's docstring states source URL, resolution, licence and citation.
Tests tests/test_precip_homog_products.py, offline: write tiny synthetic GeoTIFFs/NetCDFs to tmp_path with rasterio, check area_mean against a hand computation (including a cell outside the polygon being excluded and latitude weighting), monthly->annual and monthly->apr_sep summing, and that a monkeypatched fetch failure raises ProductUnavailable. Acceptance: pytest passes with the network disabled; `python -c "from geosoil.precip_homog.products import PRODUCTS; print(sorted(PRODUCTS))"` lists the four names. Small diff, no new dependencies (rasterio, geopandas present).

Item 3 of approved plan `peng-1184-5c519` on PENG-1184.

--- Stranded work rescued 2026-12-12: 0 changed/untracked file(s), 1 unpushed commit(s) on luke/peng-1184-precip-homog-region-masks-and-ghcn-daily with no live owner. It is saved at refs/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b (bundle /home/luke/.local/state/luke-harness/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b.bundle). Finish it from there (git checkout refs/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b -- .), or close it with a reason. ---

</details>

<details><summary>4. precip_homog: product fetchers B (Daymet, gridMET, CHIRPS, NASA POWER)</summary>

**Luke's decisions for this plan (they override anything below that disagrees):**
- Which region should the screen cover?: **Each of IA, IL, IN, OH, plus pooled core, plus Kentucky**
- Which precipitation products should be screened?: **Diem's six plus CHIRPS and NASA POWER**
- Annual totals only, or annual plus April-September?: **Annual plus April-September in the same run**
- Where should the data pull and run happen?: **On the PC as a worker job**

---

Repo luker-robinson2/soil-state-transformer (GeoSoil), base branch main. Context: Diem, J.E. (2026) 'Temporal inhomogeneities in high-resolution gridded precipitation products for the southeastern United States', HESS 30(7):1999, showed gauge-network changes (CoCoRaHS growth reads 1-5% high -> Daymet/PRISM-AN wetting steps; ASOS tipping buckets undercatch 2-10% -> nClimGrid/PRISM-LT drying steps; TerraClimate/gridMET reprocessing steps) create artificial discontinuities, ~80% in 2002-2018. PENG-1184 repeats his method for the Corn Belt. All code lives in a new subpackage geosoil/precip_homog/ (create geosoil/precip_homog/__init__.py if it does not exist yet; keep it empty or a one-line docstring). Needs geosoil/precip_homog/products.py (PRODUCTS registry, area_mean, ProductUnavailable) from the earlier ticket. Add four more fetchers to the same registry, same signature fetcher(region, years, season) -> pd.Series of regional area-mean mm, same staging dir convention data/raw/precip_homog/<product>/, open sources only:
- daymet: Daymet V4 monthly/annual totals via ORNL DAAC THREDDS NetCDF Subset Service (daymet_v4_ppt_monttl_na_<YYYY>.nc / daymet_v4_ppt_annttl_na_<YYYY>.nc) with the region bbox; Daymet is on a Lambert Conformal grid: reproject the region polygon to the file CRS before masking. If the server demands an Earthdata login, raise ProductUnavailable('daymet', 'Earthdata login required').
- gridmet: gridMET daily pr_<YYYY>.nc via http://thredds.northwestknowledge.net:8080/thredds/ncss/ (NetCDF Subset Service, bbox subset), summed to annual or Apr-Sep before masking; delete the daily subset after summing and keep only the per-year summed grid so the cache stays small.
- chirps: CHIRPS v2.0 monthly global tifs from https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_monthly/tifs/ (chirps-v2.0.<YYYY>.<MM>.tif.gz); record starts 1981, so 1980 is NaN and the series docstring says so.
- nasa_power: NASA POWER regional monthly API https://power.larc.nasa.gov/api/temporal/monthly/regional with parameters=PRECTOTCORR, community=AG, the region bbox (the API limits boxes to 10x10 degrees: split larger boxes into tiles and mosaic), start/end years; PRECTOTCORR is mm/day: multiply by days in month. Soilmetrix uses this variable in its covariates.
Tests extend tests/test_precip_homog_products.py offline: a monkeypatched POWER JSON response converts mm/day to monthly mm correctly and tiles a 15-degree box into two requests; gridMET daily->annual summing on a synthetic NetCDF; CHIRPS 1980 is NaN; Daymet polygon reprojection masks the right cells on a synthetic LCC raster. Acceptance: pytest passes offline and PRODUCTS lists all eight names. Small diff, no new dependencies.

Item 4 of approved plan `peng-1184-5c519` on PENG-1184.

--- Stranded work rescued 2026-12-12: 0 changed/untracked file(s), 1 unpushed commit(s) on luke/peng-1184-precip-homog-region-masks-and-ghcn-daily with no live owner. It is saved at refs/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b (bundle /home/luke/.local/state/luke-harness/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b.bundle). Finish it from there (git checkout refs/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b -- .), or close it with a reason. ---

</details>

<details><summary>5. precip_homog: run CLI producing break, trend and combination tables plus residual-mass figures</summary>

**Luke's decisions for this plan (they override anything below that disagrees):**
- Which region should the screen cover?: **Each of IA, IL, IN, OH, plus pooled core, plus Kentucky**
- Which precipitation products should be screened?: **Diem's six plus CHIRPS and NASA POWER**
- Annual totals only, or annual plus April-September?: **Annual plus April-September in the same run**
- Where should the data pull and run happen?: **On the PC as a worker job**

---

Repo luker-robinson2/soil-state-transformer (GeoSoil), base branch main. Context: Diem, J.E. (2026) 'Temporal inhomogeneities in high-resolution gridded precipitation products for the southeastern United States', HESS 30(7):1999, showed gauge-network changes (CoCoRaHS growth reads 1-5% high -> Daymet/PRISM-AN wetting steps; ASOS tipping buckets undercatch 2-10% -> nClimGrid/PRISM-LT drying steps; TerraClimate/gridMET reprocessing steps) create artificial discontinuities, ~80% in 2002-2018. PENG-1184 repeats his method for the Corn Belt. All code lives in a new subpackage geosoil/precip_homog/ (create geosoil/precip_homog/__init__.py if it does not exist yet; keep it empty or a one-line docstring). Needs stats.py, regions.py, reference.py and products.py from the earlier tickets. Add geosoil/precip_homog/run.py, runnable as `python -m geosoil.precip_homog.run --region cornbelt_core --season annual [--products a,b,...] [--years 1980-2024] [--out DIR]` (default out geosoil/results/precip_homog/). Also `--region all` loops over every region in REGIONS. For each region x season: build the reference series (reference.reference_series), fetch every requested product (default: all of PRODUCTS; record ProductUnavailable reasons instead of failing), then: residual_mass and split_sample_scan per product; kendall_theil per product, per combination (stats.combinations over the available products, sizes 2-4) and for the reference itself. Write:
- <region>_<season>.json: inputs (years, product list, unavailable products with reasons, reference n_stations and ids, alpha, candidate range), per-product {break_year, p, direction, shift_mm, significant, slope_mm_per_decade, tau, p_trend}, per-combination {slope, significant, |slope - reference slope| / |reference slope|}, reference trend; and the code's git commit.
- <region>_<season>_series.csv (year, reference, each product).
- <region>_<season>_rmc.png: residual-mass curves of every product vs year on one axis, vertical lines at significant break years (matplotlib, Agg backend).
- <region>_<season>.md: three markdown tables (breaks, trends, combinations sorted by closeness to reference), plus a line counting how many product x region tests were run at alpha=0.01 without multiple-testing correction.
Add a `--fixture` flag that swaps every fetcher and the reference for deterministic synthetic series (one product with an injected +5% step in 2008, one with -4% in 2005, one clean) so the CLI can be exercised offline.
Tests tests/test_precip_homog_run.py: run main(['--region','iowa','--season','annual','--fixture','--out',tmp_path]) and check the JSON lists the injected break years (+-1), directions wetter/drier, the clean product not significant, 11 combinations for 4 inputs, and the PNG and MD files exist. Acceptance: pytest passes offline. Small diff, no new dependencies.

Item 5 of approved plan `peng-1184-5c519` on PENG-1184.

--- Stranded work rescued 2026-12-12: 0 changed/untracked file(s), 1 unpushed commit(s) on luke/peng-1184-precip-homog-region-masks-and-ghcn-daily with no live owner. It is saved at refs/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b (bundle /home/luke/.local/state/luke-harness/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b.bundle). Finish it from there (git checkout refs/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b -- .), or close it with a reason. ---

</details>

<details><summary>6. Replicate Diem's SE-US result, then run the Corn Belt screen and write the findings note</summary>

**Luke's decisions for this plan (they override anything below that disagrees):**
- Which region should the screen cover?: **Each of IA, IL, IN, OH, plus pooled core, plus Kentucky**
- Which precipitation products should be screened?: **Diem's six plus CHIRPS and NASA POWER**
- Annual totals only, or annual plus April-September?: **Annual plus April-September in the same run**
- Where should the data pull and run happen?: **On the PC as a worker job**

---

General worker job (no code PR). Run it on Luke's PC if the PC worker is available (a few GB of downloads), otherwise on the laptop overnight. Use a fresh checkout of luker-robinson2/soil-state-transformer main, which by then contains geosoil/precip_homog/ (stats.py, regions.py, reference.py, products.py, run.py). Steps:
1. Correctness gate. Download Diem (2026)'s published data (doi:10.17632/37bm8hvpmk.2, Mendeley Data) and run geosoil.precip_homog.stats on his annual regional series (reference = his 120-COOP series; products Daymet, gridMET, nClimGrid, PRISM AN, PRISM LT, TerraClimate). Diem reports: Daymet and PRISM AN wetting discontinuities, nClimGrid and PRISM LT drying, TerraClimate and gridMET abrupt steps, ~80% of breaks in 2002-2018, product trends 19-48 mm/decade vs a non-significant ~30 mm/decade reference, and Daymet+nClimGrid and Daymet+nClimGrid+PRISM LT showing no significant discontinuity and landing within 10% of the reference trend. Our code must reproduce the break directions and years within +-1 year. If it does not, stop and report the mismatch table; do not run step 2.
2. Run `python -m geosoil.precip_homog.run --region all --season annual` then `--season apr_sep`. Record every ProductUnavailable reason.
3. Write the findings note: per region, which products break, year, direction, size in mm and %; whether break years line up with CoCoRaHS arrival per state (look up each state's CoCoRaHS start year on cocorahs.org and cite it; do not assume) and ASOS commissioning (mid-1990s to early 2000s); which product pairs cancel in the Corn Belt and whether they are the same as Diem's; annual vs Apr-Sep differences; the raw count of tests run at alpha 0.01 without correction, and which breaks repeat across states or products (only those count as findings); and that the COOP reference stations are inputs to several products. Save the note and the results folder path in the deliverable, file the note in the vault as a Research run, and update the vault note Research/papers/diem-2026-temporal-inhomogeneities-gridded-precipitation-southeast-us.md with a 'Corn Belt replication' section. Acceptance: the gate table plus the findings note exist, with every number traceable to a results JSON.

Item 6 of approved plan `peng-1184-5c519` on PENG-1184.

--- Stranded work rescued 2026-12-12: 0 changed/untracked file(s), 1 unpushed commit(s) on luke/peng-1184-precip-homog-region-masks-and-ghcn-daily with no live owner. It is saved at refs/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b (bundle /home/luke/.local/state/luke-harness/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b.bundle). Finish it from there (git checkout refs/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b -- .), or close it with a reason. ---

</details>

<details><summary>7. Decision note: what Corn Belt precipitation breaks mean for GeoSoil and Soilmetrix features</summary>

**Luke's decisions for this plan (they override anything below that disagrees):**
- Which region should the screen cover?: **Each of IA, IL, IN, OH, plus pooled core, plus Kentucky**
- Which precipitation products should be screened?: **Diem's six plus CHIRPS and NASA POWER**
- Annual totals only, or annual plus April-September?: **Annual plus April-September in the same run**
- Where should the data pull and run happen?: **On the PC as a worker job**

---

General worker job (a written note, no code). Input: the Corn Belt findings note and results JSONs from the previous ticket. For each precipitation input in use today, say whether the measured breaks touch it and by how much, in the units that input actually uses: GeoSoil - TerraClimate 1991-2020 monthly normals (geosoil/features/climate.py, clim_ppt_*/clim_map; a step inside 1991-2020 shifts the normal by about step x fraction of years after the break), ERA5-Land monthly precipitation (data/extraction/extract_gee.py, reanalysis, not gauge-interpolated), CHIRPS daily event features for 2022 (data/extraction/extract_gee_dynamics.py); Soilmetrix - PRISM 30-year normals (services/lakehouse/scripts/acquire_covariate_rasters.py), NASA POWER PRECTOTCORR climatology (services/lakehouse/lakehouse/ml/covariates/nasa_power.py), the Open-Meteo forecast (no history, unaffected). Then propose zero or more concrete follow-ups, each with cost and expected effect, for example: pin a product or a cancelling pair for any trend feature; flag break years as low-trust in time-series features; switch nothing because the shift is below model noise. Cross-reference PENG-1188 (gridded-product-as-label audit) where it applies. Acceptance: a one-page note with a table (input, affected?, size, proposed action) that Luke can approve or reject line by line; it builds nothing.

Item 7 of approved plan `peng-1184-5c519` on PENG-1184.

--- Stranded work rescued 2026-12-12: 0 changed/untracked file(s), 1 unpushed commit(s) on luke/peng-1184-precip-homog-region-masks-and-ghcn-daily with no live owner. It is saved at refs/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b (bundle /home/luke/.local/state/luke-harness/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b.bundle). Finish it from there (git checkout refs/rescue/2026-12-12/soil-state-transformer--luke--peng-1184-precip-homog-region-masks-and-ghcn-daily-2b0975375b -- .), or close it with a reason. ---

</details>
