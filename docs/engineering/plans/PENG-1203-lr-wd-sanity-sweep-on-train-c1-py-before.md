# PENG-1203: LR/WD sanity sweep on train_c1.py before TabM/RealMLP port

Plan `peng-1203-d09d1`, approved 2026-12-11 by the harness in night mode (under govern's rules). Linear: https://linear.app/aiterra-ag/issue/PENG-1203/lrwd-sanity-sweep-on-train-c1py-before-tabmrealmlp-port. Built by luke-harness; this file is its record.

**Status:** approved; 0 of 4 items done.

Item statuses: `done` = built and its PR opened (the PR column says whether it merged, as GitHub showed it when this file was written); `queued`, `building`, `waiting`, `parked` = not built yet; `dropped` = not built, by decision.

## Summary

GeoSoil's neural net trails LightGBM by 0.03-0.05 R² on all ten soil targets, and it has only ever run with one learning rate and weight decay. A 12-trial sweep, searched on two spatial folds and confirmed on the other three against LightGBM, shows whether part of that gap is an optimizer setting rather than the architecture. Four small tickets, no new dependencies, about 3-5 hours on one Alpine H200 slice.

## Items

| # | Item | Status | PR |
|---|---|---|---|
| 1 | GeoSoil train_c1: eval-fold subset, out-of-fold prediction output and a divergence guard | queued |  |
| 2 | GeoSoil sweep_c1.py search: seeded lr/weight-decay sweep of the C1 MLP on two spatial folds | queued |  |
| 3 | GeoSoil sweep_c1 confirm: default vs best lr/wd on unseen folds, paired against default and LightGBM | queued |  |
| 4 | GeoSoil sweep_c1.sbatch for the Alpine H200 slice, plus README and ROADMAP usage line | queued |  |

## Item details

<details><summary>1. GeoSoil train_c1: eval-fold subset, out-of-fold prediction output and a divergence guard</summary>

Repo luker-robinson2/soil-state-transformer, base main. File geosoil/train_c1.py (residual MLP, AdamW + OneCycleLR, 5 spatial folds) and tests/test_train_c1.py.

Problem: an lr/wd sweep (follow-up ticket) needs three things train_c1 cannot do today. (1) cross_validate(w, feats, args, seed, device) always validates on every fold in w['fold']; a search must validate on a subset (e.g. folds 0,1) while still training each on all other folds. (2) It returns metrics only and writes no out-of-fold predictions, so the MLP cannot be paired against LightGBM with `python -m geosoil.scorecard <oofA> --vs <oofB>`. (3) fit_predict(): if validation loss is NaN from the first epoch (a diverged high-lr run), best_state stays None and model.load_state_dict(None) raises, killing the whole job.

Build:
- cross_validate(..., eval_folds=None, return_pred=False): when eval_folds is given, loop only over those fold ids (training mask unchanged: fold != k). Metrics are computed only on rows of the evaluated folds. When return_pred=True return (metrics, pred) where pred is the full (rows x targets) array with NaN outside evaluated folds. Defaults must reproduce today's behaviour and return type exactly.
- fit_predict: track a 'diverged' condition (non-finite training or validation loss, or best_state is None at the end); in that case return an all-NaN prediction array of the right shape instead of raising, and print one warning line naming the seed. cross_validate must then report r2 as NaN for affected targets and add a top-level key 'diverged': true in its returned dict only when it happened (keep the per-target dict shape otherwise).
- CLI: --eval-folds (comma list, default all) and --oof (flag). With --oof, after each seed write results/runs/oof_mlp_<stamp>[_nb]_s<seed>/<target>.parquet with exactly baseline_c1's OOF columns: OOF_COLS = ['site_id','lon','lat','block','fold','interval','source','method_family'] (import OOF_COLS from geosoil.baseline_c1; include only columns present in w) plus 'target', 'y', 'pred', only for rows where that target is measured and the fold was evaluated. y and pred stay on the model scale (log1p for C.LOG_TARGETS, the same scale baseline_c1 writes) so scorecard --vs pairs rows on (site_id, interval) with matching y. wide_table() must keep 'source' and 'method_family' if present (add them to the kept columns list next to 'block','fold'; do not add them to feats). Record eval_folds, oof dirs and diverged in the run JSON.

Tests (CPU, tiny, extend tests/test_train_c1.py using its _long_table helper): eval_folds=[0,1] yields predictions only on folds 0/1 rows and finite r2; return_pred default keeps the old return type; an absurd lr (e.g. 1e3) does not raise and yields NaN r2 with 'diverged' true; --oof via main(argv) with --table pointing at a tiny parquet written to tmp_path (monkeypatch geosoil.config RESULTS to tmp_path) writes parquet files whose columns include site_id, interval, block, fold, target, y, pred.

Acceptance: pytest tests passes; `python -m geosoil.train_c1 --help` shows --eval-folds and --oof; with no new flags the output JSON keys and numbers are unchanged. Architecture, optimizer and schedule untouched. Public repo: no employer names. Small diff, no new dependencies.

Item 1 of approved plan `peng-1203-d09d1` on PENG-1203.

</details>

<details><summary>2. GeoSoil sweep_c1.py search: seeded lr/weight-decay sweep of the C1 MLP on two spatial folds</summary>

Repo luker-robinson2/soil-state-transformer, base main. New file geosoil/sweep_c1.py plus tests/test_sweep_c1.py. Needs train_c1.cross_validate(..., eval_folds=..., return_pred=...) and its divergence guard (previous ticket).

Why: the C1 residual MLP (geosoil/train_c1.py) has only run at lr=1e-3, weight_decay=1e-4 and trails LightGBM by 0.026-0.046 R2 on all ten targets (results/round7_summary.json, key neural_mlp_round7_mean_r2). We want to know whether some of that gap is an optimizer-scale miss. Architecture, schedule and every other flag stay exactly as train_c1's defaults; only lr and weight decay vary.

Build `python -m geosoil.sweep_c1 search` with options: --trials (default 12), --seed (default 0, design seed), --lr-range (default 1e-4,3e-2), --wd-range (default 1e-5,1e-1), --search-folds (default 0,1), --max-rows (default 80000; same sampling as train_c1: w.sample(max_rows, random_state=0)), --train-seed (default 0), --table (default C.DATA_PROC/'train_c1.parquet'), --epochs/--patience/--batch/--width/--depth/--dropout defaulting to train_c1's argparse defaults (reuse them: build the Namespace from train_c1's parser rather than duplicating numbers), --neighbours flag passed through.
- sample_params(rng, lr_range, wd_range) -> dict: log-uniform draws with numpy.random.default_rng(seed). Trial 0 is always today's config {lr: 1e-3, weight_decay: 1e-4} (record it as 'default': true); trials 1..N-1 are draws.
- Each trial calls train_c1.cross_validate(w, feats, args, seed=train_seed, device, eval_folds=search_folds) once (load the table once via baseline_c1.load_topsoil + train_c1.wide_table, as train_c1.main does). Score = mean over targets of r2 (ignore NaN targets that have no rows; a diverged trial scores -inf and is recorded with 'diverged': true). Also store per-target r2 and wall seconds.
- Write results/runs/sweep_c1_<YYYYmmddTHHMM>.json after EVERY trial (a walltime kill keeps finished trials): config, design seed, ranges, trials list, best (index, lr, weight_decay, score, delta vs trial 0 per target), and boundary flags: 'lr_at_edge' / 'wd_at_edge' true when the best value lies in the outer 10% (in log space) of its range.
- Print one line per trial: index, lr, wd, mean r2, delta vs default.
- Device: cuda if available else cpu, as train_c1.

Tests (CPU, seconds): sample_params is reproducible for a seed and stays inside both ranges in log space; trial 0 is the default config; run search via main(argv) on a tiny synthetic table (reuse the _long_table pattern from tests/test_train_c1.py, write it to tmp_path parquet, monkeypatch geosoil.config RESULTS to tmp_path, --trials 3 --epochs 3 --width 32 --depth 1 --search-folds 0,1) and assert the JSON has 3 trials, a best entry and boundary flags; a trial with a huge lr range (e.g. --lr-range 1e2,1e3) is recorded as diverged without crashing.

Acceptance: pytest tests passes; `python -m geosoil.sweep_c1 search --help` works; no edits to train_c1.py beyond what the previous ticket added. Uses numpy random only (Optuna is NOT installed and must not be added). Public repo: no employer names. Small diff, no new dependencies.

Item 2 of approved plan `peng-1203-d09d1` on PENG-1203.

</details>

<details><summary>3. GeoSoil sweep_c1 confirm: default vs best lr/wd on unseen folds, paired against default and LightGBM</summary>

Repo luker-robinson2/soil-state-transformer, base main. Extend geosoil/sweep_c1.py with a `confirm` subcommand and extend tests/test_sweep_c1.py. Needs the search subcommand (previous ticket) and train_c1's --oof/return_pred support.

Why: the search picks a best (lr, weight_decay) on folds 0,1 of a row subsample, which is optimistic. Confirmation must use folds the search never validated on, at full rows, over several seeds, and pair the result against both today's MLP config and LightGBM's out-of-fold predictions.

Build `python -m geosoil.sweep_c1 confirm <sweep_c1_*.json>` with options --eval-folds (default 2,3,4), --seeds (default 0,1,2), --max-rows (default 0 = all rows), --vs-lgbm <results/runs/oof_<stamp> dir> (optional; LightGBM OOF written by baseline_c1, one <target>.parquet per target), --table as in search, --gap-share (default 0.333), --min-targets (default 6).
- Read the sweep JSON; take trial 0 (default) and best. For each config and each seed run train_c1.cross_validate(..., eval_folds=eval_folds, return_pred=True). Average predictions over seeds per config (the seed-ensemble is what we compare; also record per-seed r2). Write OOF dirs results/runs/oof_mlp_default_<stamp>/ and oof_mlp_best_<stamp>/ in baseline_c1's format (OOF_COLS from geosoil.baseline_c1 that are present + target, y, pred; model scale, log1p for C.LOG_TARGETS), only evaluated-fold rows with a measured target.
- Paired tests via geosoil.scorecard.compare(a_df, b_df) (it merges on site_id, interval and keeps rows with matching y, then calls metrics.paired_compare): default -> best per target; if --vs-lgbm given, LightGBM -> default and LightGBM -> best, restricting the LightGBM frame to the evaluated folds. Record shared-row counts for every pairing.
- Per target compute r2 of each config on the shared rows, delta_r2 (best - default), and when LightGBM is available gap = r2_lgbm - r2_default and gap_closed = delta_r2 / gap (null if gap <= 0).
- Verdict: 'pass' when best beats default with the paired CI on delta MSE excluding 0 (lower bound > 0) on >= min_targets targets AND the median gap_closed across targets >= gap_share (when LightGBM is absent, use delta_r2 >= 0.012 on the median target instead and say so in the JSON); 'inconclusive' when the sweep JSON flags lr_at_edge or wd_at_edge and the verdict is not pass; otherwise 'fail'. Write results/runs/sweep_c1_confirm_<stamp>.json with config, both lr/wd pairs, per-target table, pairings, shared rows, verdict and the rule text. Print a compact per-target table.

Tests (CPU, seconds): on the tiny synthetic table from the search test, run search (--trials 2) then confirm with --eval-folds 2,3,4 --seeds 0,1 --epochs 3 --width 32 --depth 1; assert both OOF dirs exist with the right columns, the confirm JSON has per-target entries, shared-row counts > 0 and a verdict in {pass, fail, inconclusive}; build a fake LightGBM OOF dir from the default OOF (pred + noise) and assert gap fields are filled when --vs-lgbm is passed. Monkeypatch geosoil.config RESULTS to tmp_path.

Acceptance: pytest tests passes; `python -m geosoil.sweep_c1 confirm --help` works; never reads rows with split == 'test' (train_c1's loader already filters to train). Public repo: no employer names. Small diff, no new dependencies.

Item 3 of approved plan `peng-1203-d09d1` on PENG-1203.

</details>

<details><summary>4. GeoSoil sweep_c1.sbatch for the Alpine H200 slice, plus README and ROADMAP usage line</summary>

Repo luker-robinson2/soil-state-transformer, base main. New scripts/slurm/sweep_c1.sbatch; one usage line in geosoil/README.md and a note in docs/ROADMAP.md row I2. Needs geosoil/sweep_c1.py with search and confirm (previous ticket).

Build the sbatch by copying the header and environment block of scripts/slurm/train_c1.sbatch exactly (account ucb-general, partition ah200, qos gpu-normal, gres gpu:h200_3g.71gb:1, 8 CPUs, 64G, module purge; module load gcc/11.2.0 miniforge cuda; conda activate geosoil; nvidia-smi -L), job name geosoil-sweep-c1, --time=08:00:00, output logs/sweep_c1_%j.out. Body: run `python -m geosoil.sweep_c1 search --trials ${TRIALS:-12} --max-rows ${MAX_ROWS:-80000}`, capture the JSON path it wrote (the newest results/runs/sweep_c1_*.json that is not *_confirm_*), then `python -m geosoil.sweep_c1 confirm <that json> --seeds ${SEEDS:-0,1,2}` adding `--vs-lgbm ${LGBM_OOF}` only when LGBM_OOF is set and is a directory. End with `echo "SWEEP_C1 OK"`. Add the same override comment train_c1.sbatch has for the A100 partition. Keep `set -euo pipefail`.

Docs: README usage block gains `sbatch --export=ALL,LGBM_OOF=results/runs/oof_<round8 stamp> scripts/slurm/sweep_c1.sbatch  # lr/wd sanity sweep of the C1 MLP (PENG-1203)`. ROADMAP I2 row: append one sentence that an lr/wd sweep (geosoil/sweep_c1.py: search on folds 0-1, confirm on folds 2-4, paired vs LightGBM) exists and must be read before any TabM/RealMLP port. No result numbers (none exist yet).

Acceptance: `bash -n scripts/slurm/sweep_c1.sbatch` passes; pytest tests passes; no other files changed. Public repo: no employer names. Small diff, no new dependencies.

Item 4 of approved plan `peng-1203-d09d1` on PENG-1203.

</details>
