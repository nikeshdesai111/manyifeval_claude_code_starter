# Awkwardness: does rule–task awkwardness explain the probe's task advantage? (K10, exploratory)

Spec: `PRESPEC_awkwardness.md` (sha256 in `PRESPEC_awkwardness.sha256`, recorded before any run). In short: a rule is
awkward for a task when following it is far from what the model writes for that task anyway. Measured from 20
rule-free responses per task per model; tested by whether adding awkwardness to B2 closes B2's gap to H2 on the task x
rule interaction residuals.

## Run order

All Mac commands from the repo root with `PYTHONPATH=src` (the repo venv). Betty commands from `~/mife/repo`.

Shortcut: `bash pilots/awkwardness/code/run_mac.sh build` (or `push`), then `submit` (smoke job, then the 3 full jobs, chained on
Betty), `status` to check, and `finish` (fetch, score, tests, TRAIN, TEST) runs the steps
below in groups from the Mac (it uses ssh for the Betty steps).

| # | where | command | what it does |
|---|---|---|---|
| 1 | Mac | `python pilots/awkwardness/code/build.py tasks` | 216 task texts (`data/inputs/tasks.parquet`) |
| 2 | Mac | `python pilots/awkwardness/code/build.py tokenize --model gemma2b` (then `llama`, `gemma9b`) | K10 chat template + revision; worklist of 20 seeds per task |
| 3 | Mac | `bash pilots/awkwardness/code/stage.sh push` | code + inputs to Betty, sha256-checked |
| 4 | Betty | `sbatch --export=ALL,MAXREC=50 pilots/awkwardness/code/awk.sbatch gemma2b` | smoke test (50 records) |
| 5 | Betty | `sbatch --export=ALL pilots/awkwardness/code/awk.sbatch gemma2b` (and `llama`, `gemma9b`) | 4,320 records per model; add `HK_HF_CACHE=...` as for K10 if weights are on project storage |
| 6 | Mac | `bash pilots/awkwardness/code/stage.sh fetch gemma2b` (each model) | generations back, md5-checked |
| 7 | Mac | `python pilots/awkwardness/code/score.py gemma2b` (each model) | verifier + continuous distance per (task, exact rule) → `data/scores/<model>_cells.parquet` |
| 8 | Mac | `MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b python pilots/awkwardness/code/analysis.py` | TRAIN: reliability, test a, test b (OOF stacking); saves coefficients |
| 9 | Mac | the same with `MIFE_K10_SPLIT=test` | TEST: TRAIN coefficients applied unchanged |

Steps 1–7 read no K10 rule-bearing response, label or feature. Step 9 refuses to run without the TRAIN tables, and
both 8 and 9 refuse to run if the spec no longer matches its hash.

## Outputs (`tables/`)

- `awk_reliability_{split}.csv`: split-half reliability of double-centred awkwardness (pooled and per type).
- `awk_scores_{split}.csv`: per model and awkwardness variant (primary, binary, continuous, cross-model):
  `a_corr_A_obs` (test a), `b_share_explained` (primary), gap, % error cuts, correlations of each stacked predictor.
- `awk_by_type_{split}.csv`: per-type correlations of awkwardness with the observed, B2 and H2 residuals.
- `awk_coefs_train.csv`: per-type stacking coefficients fitted on all TRAIN pools.

## Notes

- Gemma's `<end_of_turn>` is a stop token here (K10's gemma9b run lacked it); scoring cuts at the first literal
  `<end_of_turn>` exactly as K10 verification does, so the scored text is the same either way.
- Tests: `tests/test_awkwardness.py` (synthetic data only; checks measure directions, aggregation, the TRAIN-only
  z-scoring, and that the share is ~1 when the probe's edge is awkwardness and ~0 when it is not).

## Overlap addendum (2026-12-02)

`PRESPEC_awkwardness_overlap.md` (sha256 in `PRESPEC_awkwardness_overlap.sha256`, recorded before the run) replaces the
original share as the size of the result: the **overlap share** adds awkwardness to both B2 and H2, so it counts only
the part of the probe's edge that awkwardness shares (the original share also counts awkwardness's own predictive
value and can exceed 1). Run `code/overlap.py` with `MIFE_K10_SPLIT=train`, then `test` (same environment as step 8).
Outputs `tables/awk_overlap_{split}.csv`, `awk_overlap_by_type_{split}.csv`, `awk_capword_check_{split}.csv`; results
and the wording for the paper in `RESULTS_overlap.md`.
