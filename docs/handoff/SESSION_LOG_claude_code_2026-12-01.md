# Session log: Claude Code on the Mac (difficulty-dataset)

## 2026-12-01, request 1: read the handoff and help with section 4a
- Fast-forwarded the local branch to bd12a4c (handoff doc only). A plain `git pull` follows `claude/project-thread-sg1u0u` and would not have brought it in.
- Checked locally, metadata only (no responses read): worklist and tokenized sha256 match `build_summary.json` for all three models; 16 chunks x 75,000 records each; TRAIN chunks 0-9, TEST chunks 10-15; Gemma extra stop token 107; `--time` and `env/max_gb` behave as the handoff says.
- Nothing was run on Betty; section 4a commands were handed to Nicky.

## 2026-12-01, request 2: "You have access to terminal, you can do it all. Please go ahead" (4a on Betty)
- Preflight passed: quota 37.93 of 50 GB used (12.07 GB free); all 13 input files and the 3 code files match the Mac sha256; no mife-diffmain jobs queued; smoke shards present in betty_steps.
- Set `betty_steps/env/max_gb` to 8 and submitted `gen`, array 0-15%8, `--time=02:00:00`: gemma2b 11457527, llama 11457528, gemma9b 11457529.
- Other project's jobs (mife-awk 11442117-19) left untouched. Nothing deleted, fetched or read.
- After submission all three arrays were pending with no start estimate.

## 2026-12-01, request 3: "Yes, push log"
- Committed and pushed this log only; other untracked files left as they were.

## 2026-12-01, request 4: carry the K10 extraction, CV/tuning and all results-page analyses over to the difficulty build
- Read the K10 results page (artifact 3ivGJVSs7uo7u9SKV6v5rH) and its code (`src/mife/k10paper`, `pilots/results_page_v2`, branch claude/results-page-v2).
- New package `src/mife/difficulty/probe/` (re-pointed K10 snapshot): kdata (TRAIN loaders, TEST guard), folds (5 x 4 TRAIN groups, one per task type, seed 20261201; written to results/difficulty/cv/folds.json), features (structure, BGE-M3, BF16 hidden/attention decode), cv/extra/run_cv (K10 recipe unchanged except gemma9b rows and folds), predict (TEST, refuses while sealed), ev/ (Evaluations 1-2, failure by k, position rework, significance tests, figures), cards/ (results-page cards A-D), ev/levels.py (rule level x step level, matched step effects, interaction), run_eval.py (driver), synth.py (tests only). Extra reference REF_design (structure + designed levels).
- Extraction: features.py unchanged; added `sync` to difficulty_main_stage.sh and scripts/mac/difficulty_sync_loop.sh (K10 copy-back pattern; deletes verified shards on Betty, so not run).
- Tested: tests/difficulty/test_probe.py (9 pass); synthetic end-to-end run in scratch (decode, selection with boundary expansion and comparison 8, refit/freeze, all 17 analysis steps, TEST guard refuses). Fixed two K10 assumptions found by the run (append-shape slope on TRAIN transitions; one-model figure axes). BGE-M3 smoke on real prompts OK (about 4-5 h for all TRAIN on the Mac).
- Methods and run order: docs/probe_k10_carryover_2026-12-01.md. Nothing run on Betty; nothing committed.

## 2026-12-01, request 5: "Yes, submit smokes" (feature smoke on Betty)
- 19:28 ET: features.py on Betty matches the tested copy (f8714964); no feature jobs queued.
- Submitted `feat`, MAXREC=200, `--array=0`, 1 h limit, DM_OUT=betty_steps: gemma2b 11460840, llama 11460842, gemma9b 11460844.
- Pass: each log ends `DONE feat <model> chunk 0`; 200 prompts committed (index_*.parquet) per model; meta_*.json gives per-prompt time and peak GPU memory.
