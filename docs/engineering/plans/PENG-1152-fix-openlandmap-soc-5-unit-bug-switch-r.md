# PENG-1152: Fix OpenLandMap SOC ×5 unit bug, switch R² to pooled OOF, and correct KSSL-validation claims in GeoSoil/alphae

Plan `peng-1152-de12d`, approved 2026-11-29 by Luke in the Plan Inbox. Linear: https://linear.app/aiterra-ag/issue/PENG-1152/fix-openlandmap-soc-5-unit-bug-switch-r-to-pooled-oof-and-correct-kssl. Built by luke-harness; this file is its record.

**Status:** approved; 0 of 3 items done.

Item statuses: `done` = built and its PR opened (the PR column says whether it merged, as GitHub showed it when this file was written); `queued`, `building`, `waiting`, `parked` = not built yet; `dropped` = not built, by decision.

## Summary

Legacy GeoSoil and alphaearth-soc read OpenLandMap SOC 5x too small. With the fix, an OpenLandMap-trained model transfers to lab SOC at R² about +0.37, not −0.44, so the white paper's SOC 'collapse' was the bug. One PR fixes the code, switches the R scripts to pooled out-of-fold R², and rewords the 'verified against KSSL' claim. A small follow-up re-runs the R analyses once two R packages are installed. Round-8 numbers don't change.

## Luke's decisions

- How should the corrected numbers land?: **One PR now; R-only numbers marked 're-run pending'**
- Install the R packages ranger and spdep so the paper's analyses can be re-run?: **Port the CVs to Python instead**
- What replaces the −0.44 OpenLandMap-to-lab transfer number?: **Retrain the legacy JEPA model**
- Reword the 'verified against KSSL' claim now, or also run a real KSSL test?: **Reword now; real KSSL test later, only if you want it**

**Note:** look into running on curc through juypter notebook in chrome for now or better yet by api

## Items

| # | Item | Status | PR |
|---|---|---|---|
| 1 | GeoSoil packet 03 (one PR): OpenLandMap SOC x5 at read time, pooled-OOF R2 with balanced block folds, legacy re-check, corrected KSSL claims, ROADMAP note | superseded |  |
| 2 | GeoSoil: re-run the alphaearth-soc R analyses with the fixed code and fill in the pooled-OOF numbers | dropped |  |
| 3 | GeoSoil: port the alphaearth-soc CV analyses to Python and fill the pooled-OOF numbers | dropped |  |
| 4 | GeoSoil: retrain the legacy JEPA on corrected OLM SOC and get a replacement for the -0.44 transfer number | superseded |  |
| 5 | Spike: CURC access via Jupyter (browser) now, API path later, for JEPA retrain | superseded |  |

## Item details

<details><summary>1. GeoSoil packet 03 (one PR): OpenLandMap SOC x5 at read time, pooled-OOF R2 with balanced block folds, legacy re-check, corrected KSSL claims, ROADMAP note</summary>

**Luke's decisions for this plan (they override anything below that disagrees):**
- How should the corrected numbers land?: **One PR now; R-only numbers marked 're-run pending'**
- Install the R packages ranger and spdep so the paper's analyses can be re-run?: **Port the CVs to Python instead**
- What replaces the −0.44 OpenLandMap-to-lab transfer number?: **Retrain the legacy JEPA model**
- Reword the 'verified against KSSL' claim now, or also run a real KSSL test?: **Reword now; real KSSL test later, only if you want it**

**Luke's note:** look into running on curc through juypter notebook in chrome for now or better yet by api

---

Repo: soil-state-transformer (GeoSoil, luker-robinson2/soil-state-transformer, public research repo), base main (HEAD a24ed87 when planned). Re-read every cited line before editing; line numbers are from a24ed87 and may have moved. Local runs only: pytest and Rscript parse checks; do NOT run anything on Earth Engine, Alpine or any cloud. Public repo: no employer or company names. Small diff, no new dependencies (pandas, numpy, lightgbm, pytest are already in .venv). ONE PR for this whole ticket (Luke's rule for review packet 03).

BACKGROUND. The Earth Engine layer OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02 stores SOC in units of 5 g/kg (catalog: 'x 5 g / kg'). The committed CSVs hold the raw integers: alphaearth-soc/future_work/data/soil_unified.csv column soc (0-41, median 3), alphaearth-soc/data/soil_samples.csv column soc, and alphaearth-soc/future_work/data/kssl_with_features.csv column soc_olm. Every reader treats them as g/kg, so all OLM SOC is 5x too small. Measured from the committed kssl_with_features.csv (n=2,930 rows with both values): median soc_g_kg/soc_olm = 4.04; true R2 (1-SSE/SST) of OLM vs lab = 0.070 as read, 0.625 after x5; squared correlation 0.634 either way; bias (lab-OLM) +16.0 g/kg as read, -3.7 after x5; RMSE 39.4 -> 25.0 g/kg. LightGBM (400 trees, lr 0.03, 31 leaves) trained on soil_unified.csv AlphaEarth A00..A63 -> log1p(soc), tested on the 157 split=='test' rows of kssl_with_features.csv: R2 -0.464 as read (reproduces the JEPA -0.44 in geosoil/results/verification_jepa.json), +0.367 with soc x5 (RMSE 13.2 g/kg, bias -0.4). Other OLM bands are already scaled right in Python (geosoil/data.py: ph_x10/10, bd/100, sand/clay %). The current round-8 corpus (geosoil/corpus, geosoil/features) does not read any OpenLandMap/SOL image (olm_compendium.py reads the OpenLandMap SoilSamples point compendium, lab g/kg, a different product), so round-8 numbers do not change.

DO:
1) Python fix. In geosoil/config.py add OLM_SOC_SCALE = 5.0 with a one-line comment (GEE layer stores SOC in 5 g/kg units). geosoil/data.py load_openlandmap (around line 37): out['soc'] = df['soc'] * C.OLM_SOC_SCALE  # 5 g/kg units -> g/kg. Do not touch load_kssl (soc_g_kg is lab g/kg).
2) New small module geosoil/legacy_recheck.py (python -m geosoil.legacy_recheck): reads the two committed CSVs via C.DATA_RAW, computes (a) OLM-vs-lab agreement on kssl_with_features.csv rows with both soc_olm and soc_g_kg, as read and x OLM_SOC_SCALE: n, median ratio, true R2 (1-SSE/SST), squared correlation raw and on log1p, bias, RMSE; (b) the LightGBM OLM->lab transfer above (fixed seed, n_jobs=2) for scale 1 and scale 5, reporting R2/RMSE/bias via geosoil.metrics where it fits. Writes geosoil/results/legacy_olm_recheck.json and prints a short table. Keep it under ~90 lines. Run it once locally (it takes well under a minute) and commit the JSON.
3) Tests (tests/test_legacy_olm.py, synthetic fixtures in the style of existing tests, monkeypatch C.DATA_RAW to tmp_path): load_openlandmap multiplies soc by 5 and leaves ph/bd conversion unchanged; the agreement function returns true R2 != squared correlation for a biased predictor (e.g. pred = 0.2*obs gives r2_pearson 1.0 and R2 < 0.5); scale handling in legacy_recheck. Plus one test that reads the committed alphaearth-soc/future_work/data/kssl_with_features.csv (it is in git) and asserts the median lab/OLM ratio after x5 is between 0.6 and 1.2 (guards against the bug coming back). Full pytest suite must stay green.
4) R scripts (alphaearth-soc/analysis/soil_analysis.Rmd, alphaearth-soc/future_work/scripts/run_multi_target.R, run_s2_baseline.R, run_kssl_validation.R, 99_followup_analysis.Rmd): (a) right after reading, scale OLM SOC: soc <- soc * 5 (soil_unified/soil_samples) and soc_olm <- soc_olm * 5 (kssl_with_features), with a comment; fix the axis label 'OpenLandMap SOC (g/kg)' and the plot title 'OpenLandMap underestimates lab SOC' in run_kssl_validation.R (~lines 146-153) to neutral wording. (b) Replace fold assignment sample(1:5, length(ub), replace=TRUE) with balanced block folds: shuffle the unique blocks with the existing seed and assign rep_len(1:5, length(ub)). (c) Replace per-fold r2 = cor(pred, obs)^2 averaged over folds with pooled out-of-fold scoring: collect OOF predictions for all rows, R2 = 1 - sum((obs-pred)^2)/sum((obs-mean(obs))^2), RMSE on pooled OOF; keep squared correlation only as a separately named column (r2_pearson). (d) Replace boot::boot over the 5 fold values (BCa) with a block bootstrap of the pooled OOF rows (resample blocks with replacement, R = 2000, percentile 95% CI). Put the OOF scoring and block bootstrap in one small shared helper file alphaearth-soc/future_work/scripts/oof_metrics.R and source() it, rather than copying code five times; the Rmd may inline it. (e) Replace the absolute '/Users/lukerobinson/Dropbox/...' paths with paths relative to the script's repo location (e.g. file.path('..','data',...) consistent with soil_analysis.Rmd). The R packages ranger and spdep are NOT installed on this machine and you must not install anything: verify each edited file with Rscript -e 'invisible(parse(file="<path>"))' (for .Rmd, knitr::purl to a temp file then parse). Do not re-knit PDFs.
5) alphaearth-soc/future_work/scripts/03_ingest_kssl.py (~line 192, unused): remove c_tot_ncs and c_tot from the soc_pct_0_30 candidate list so total carbon can never be picked as SOC; keep organic-carbon columns; add a one-line comment why.
6) Claims (exact wording is yours, keep it short and plain; a dated 'Correction 2026-11' note is fine):
 - 'Verified against lab-measured KSSL truth under spatial-block CV' (README.md ~line 15, docs/research/SOTA-survey.md ~5, geosoil/README.md ~28) -> say the legacy check is a transfer test on 157 held-out WoSIS-CONUS lab pedons (split inherited from the Soil State Transformer 10-degree WoSIS grid), not KSSL and not spatial CV; the current corpus-based model (round 8) is the one scored with 1-degree spatial-block CV on lab labels.
 - The SOC transfer number -0.44 (geosoil/README.md ~117-123, docs/whitepaper/main.tex ~35 and ~192-213 Table tab:truth, docs/WHITE_PAPER.md ~18 abstract, docs/research/CORPUS-PLAN.md ~76, docs/research/CURC-PLAN.md ~42): replace with the scale-5 LightGBM transfer number from legacy_olm_recheck.json, labelled 'LightGBM, OLM-trained -> 157 lab pedons, after the x5 unit fix', and state plainly that the earlier SOC collapse was a unit error: SOC does transfer (about 0.37) while the texture finding (AlphaEarth alone gives R2 < 0 on lab texture) is unaffected. Do not soften or overclaim (157 rows, one split). Leave the non-SOC transfer numbers (pH 0.58, sand 0.12, clay 0.09, BD 0.22) with a note that they come from the pre-fix JEPA run (their labels were unaffected by the SOC scale, but the model was trained alongside wrong SOC).
 - 'OpenLandMap underestimates lab SOC' / bias +15.8 g/kg / RMSE 39.1 (alphaearth-soc/future_work/paper/main.tex ~220-232): replace with the x5 agreement numbers from the JSON (bias about -3.7 g/kg, RMSE about 25, true R2 about 0.62, squared correlation 0.63, log1p squared correlation 0.535).
 - 'R2 = 0.75 out-of-fold' (README.md ~43, alphaearth-soc/README.md ~14 and ~43, alphaearth-soc/paper/main.tex ~37/206/237, alphaearth-soc/future_work/README.md ~8, future_work/paper/main.tex ~28/58/125/149/184, docs/research/DATA-ROADMAP.md ~3, docs/WHITE_PAPER.md ~18): say it was the mean of per-fold squared correlations on pre-fix (5x too small) SOC, and that a pooled out-of-fold R2 re-run is pending (expected near 0.70). Do not invent the final number.
 - alphaearth-soc/future_work/01_multi_target.md ~22: unit column for SOC -> '5 g/kg (x5 on read)'.
 - geosoil/results/cv_jepa.json is left as is, but where docs quote its SOC RMSE in g/kg, note those RMSEs are in 5 g/kg units.
7) docs/ROADMAP.md: add a short dated note under 'Where things stand' (3-5 lines): legacy OLM SOC x5 unit fix; OLM->lab SOC transfer -0.46 -> +0.37 (LightGBM re-check); 0.75 headline pending pooled-OOF re-run; round-8 numbers unchanged because the corpus never reads the OLM SOC raster. Another PR (packet 01) may also add a ROADMAP note; if it has merged, rebase and keep both.

ACCEPTANCE: pytest green including tests/test_legacy_olm.py; geosoil/results/legacy_olm_recheck.json committed and its scale-5 transfer R2 between 0.25 and 0.5 and scale-1 below 0; every edited R/Rmd file parses; `git grep -n -i 'underestimates lab\|verified against lab-measured KSSL\|-0.44\|−0.44'` returns nothing outside a dated correction note; no OpenLandMap SOC read anywhere without the x5; no new dependencies.

Item 1 of approved plan `peng-1152-de12d` on PENG-1152.

</details>

<details><summary>2. GeoSoil: re-run the alphaearth-soc R analyses with the fixed code and fill in the pooled-OOF numbers</summary>

**Luke's decisions for this plan (they override anything below that disagrees):**
- How should the corrected numbers land?: **One PR now; R-only numbers marked 're-run pending'**
- Install the R packages ranger and spdep so the paper's analyses can be re-run?: **Port the CVs to Python instead**
- What replaces the −0.44 OpenLandMap-to-lab transfer number?: **Retrain the legacy JEPA model**
- Reword the 'verified against KSSL' claim now, or also run a real KSSL test?: **Reword now; real KSSL test later, only if you want it**

**Luke's note:** look into running on curc through juypter notebook in chrome for now or better yet by api

---

Repo: soil-state-transformer (GeoSoil, luker-robinson2/soil-state-transformer, public research repo), base main (HEAD a24ed87 when planned). Re-read every cited line before editing; line numbers are from a24ed87 and may have moved. Local runs only: pytest and Rscript parse checks; do NOT run anything on Earth Engine, Alpine or any cloud. Public repo: no employer or company names. Small diff, no new dependencies (pandas, numpy, lightgbm, pytest are already in .venv). Runs only after ticket 1 (packet 03 PR: OLM SOC x5, pooled OOF scoring helper alphaearth-soc/future_work/scripts/oof_metrics.R, balanced block folds) has merged into main. Before starting, check that the R packages ranger, spdep, tidyverse and boot load: Rscript -e 'for(p in c("ranger","spdep","tidyverse","boot")) stopifnot(requireNamespace(p, quietly=TRUE))'. If any is missing, stop and report that; never install packages yourself.

DO: run, locally and with the seeds already in the scripts, alphaearth-soc/future_work/scripts/run_multi_target.R, run_s2_baseline.R and run_kssl_validation.R from the directory their relative paths expect, and purl+run the CV chunk of alphaearth-soc/analysis/soil_analysis.Rmd (do not re-knit the PDF). Save their CSV outputs where the scripts already write them (alphaearth-soc/future_work/data/phaseB_*/phaseC_*/phaseF_*.csv) so the committed CSVs reflect the fixed code. Then replace every 're-run pending' placeholder that ticket 1 left (git grep -n -i 're-run pending') with the new pooled-OOF numbers and their block-bootstrap 95% CIs: README.md, alphaearth-soc/README.md, alphaearth-soc/paper/main.tex, alphaearth-soc/future_work/README.md, alphaearth-soc/future_work/paper/main.tex, docs/research/DATA-ROADMAP.md, docs/WHITE_PAPER.md. Add one line to the dated note in docs/ROADMAP.md with the corrected alphaearth-soc headline. Leave the PDFs alone (say in the PR body they are stale until re-knit).

ACCEPTANCE: the three R scripts and the Rmd CV chunk run to completion locally; the updated CSVs are committed; git grep -i 're-run pending' returns nothing; every new number in the docs matches a value in a committed CSV (list each number and its CSV in the PR body); pytest still green.

Item 2 of approved plan `peng-1152-de12d` on PENG-1152.

</details>

<details><summary>3. GeoSoil: port the alphaearth-soc CV analyses to Python and fill the pooled-OOF numbers</summary>

**Luke's decisions for this plan (they override anything below that disagrees):**
- How should the corrected numbers land?: **One PR now; R-only numbers marked 're-run pending'**
- Install the R packages ranger and spdep so the paper's analyses can be re-run?: **Port the CVs to Python instead**
- What replaces the −0.44 OpenLandMap-to-lab transfer number?: **Retrain the legacy JEPA model**
- Reword the 'verified against KSSL' claim now, or also run a real KSSL test?: **Reword now; real KSSL test later, only if you want it**

**Luke's note:** look into running on curc through juypter notebook in chrome for now or better yet by api

---

Repo: soil-state-transformer (GeoSoil). Port the R cross-validation in alphaearth-soc/future_work/scripts/run_multi_target.R, run_s2_baseline.R, run_kssl_validation.R and the CV chunk of alphaearth-soc/analysis/soil_analysis.Rmd to Python. Use the existing geosoil package and .venv (pandas, numpy, lightgbm, pytest only). Do not install R packages. Implement: (1) balanced block folds: shuffle the unique spatial blocks with the existing seed and assign folds round-robin, so fold sizes differ by at most one block; (2) pooled out-of-fold scoring: R2 = 1 - SSE/SST over all OOF rows, plus RMSE; squared correlation only as a separately named column r2_pearson; (3) block bootstrap of pooled OOF rows (resample blocks with replacement, R = 2000), percentile 95% CI. Write the CSVs where the R scripts write them (alphaearth-soc/future_work/data/phaseB_*, phaseC_*, phaseF_*.csv) so the committed files reflect the Python code. Then replace every 're-run pending' placeholder (git grep -n -i 're-run pending') with the new pooled-OOF numbers and their 95% CIs in README.md, alphaearth-soc/README.md, alphaearth-soc/paper/main.tex, alphaearth-soc/future_work/README.md, alphaearth-soc/future_work/paper/main.tex, docs/research/DATA-ROADMAP.md and docs/WHITE_PAPER.md, and add the corrected headline to the dated note in docs/ROADMAP.md. Leave the PDFs alone and say in the PR body they are stale until re-knit. Acceptance: pytest green; git grep -i 're-run pending' returns nothing; each new number in the docs appears in a committed CSV, listed in the PR body with its CSV. Run locally only; do not run on Earth Engine, Alpine or cloud. Public repo: no employer or company names.

Item 3 of approved plan `peng-1152-de12d` on PENG-1152.

</details>

<details><summary>4. GeoSoil: retrain the legacy JEPA on corrected OLM SOC and get a replacement for the -0.44 transfer number</summary>

**Luke's decisions for this plan (they override anything below that disagrees):**
- How should the corrected numbers land?: **One PR now; R-only numbers marked 're-run pending'**
- Install the R packages ranger and spdep so the paper's analyses can be re-run?: **Port the CVs to Python instead**
- What replaces the −0.44 OpenLandMap-to-lab transfer number?: **Retrain the legacy JEPA model**
- Reword the 'verified against KSSL' claim now, or also run a real KSSL test?: **Reword now; real KSSL test later, only if you want it**

**Luke's note:** look into running on curc through juypter notebook in chrome for now or better yet by api

---

Repo: soil-state-transformer (GeoSoil). Luke chose to retrain the legacy JEPA model rather than report the LightGBM transfer number as the replacement for the -0.44 OpenLandMap-to-lab figure. Step 1: write a short decision note (docs/research/ or the PR body) on how to reach curc (CU Research Computing) for this run: Jupyter notebook in Chrome, or the API, with the trade-offs. Step 2: retrain the legacy JEPA on OpenLandMap SOC after the x5 scale fix (OLM_SOC_SCALE = 5.0 in geosoil/config.py, from the packet 03 PR), using the same split and seed as the original run. Step 3: score it on the 157 held-out KSSL test rows and write the result to geosoil/results/verification_jepa.json (or a new file that names the retrain). Replace the -0.44 figure in README.md, geosoil/README.md and docs/ROADMAP.md with the new number, labelled as a transfer test on the 157 held-out WoSIS-CONUS pedons, not KSSL and not spatial CV. Acceptance: the JSON is committed, every new number in the docs matches it, and pytest stays green. Do not run anything on Alpine or cloud beyond what Luke approves for curc.

Item 4 of approved plan `peng-1152-de12d` on PENG-1152.

</details>

<details><summary>5. Spike: CURC access via Jupyter (browser) now, API path later, for JEPA retrain</summary>

**Luke's decisions for this plan (they override anything below that disagrees):**
- How should the corrected numbers land?: **One PR now; R-only numbers marked 're-run pending'**
- Install the R packages ranger and spdep so the paper's analyses can be re-run?: **Port the CVs to Python instead**
- What replaces the −0.44 OpenLandMap-to-lab transfer number?: **Retrain the legacy JEPA model**
- Reword the 'verified against KSSL' claim now, or also run a real KSSL test?: **Reword now; real KSSL test later, only if you want it**

**Luke's note:** look into running on curc through juypter notebook in chrome for now or better yet by api

---

Investigate running the legacy JEPA retrain job on CURC (CU Research Computing). Short-term: document and verify access via CURC's OnDemand/JupyterHub in Chrome, confirm a notebook can reach the needed data and run a training step. Also scope the better long-term path: CURC's API/CLI (e.g. Slurm REST API or SSH+sbatch) for non-interactive submission from luke-harness. Produce a short decision note (docs/research/ or similar) covering: how to authenticate, how to stage data, which path (Jupyter vs API) item 4's JEPA retrain should use, and any blockers. Acceptance: note committed, item 4's retrain step references it instead of re-deriving the same research.

Item 5 of approved plan `peng-1152-de12d` on PENG-1152 (added for Luke's choices: Luke's note: look into running on curc through jupyter notebook in chrome for now or better yet by api; nothing in the plan covers the CURC access investigation itself (item 4 assumes CURC access as a step but doesn't scope Jupyter-vs-API).).

</details>
