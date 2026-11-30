# Difficulty main build: Betty runbook (2026-11-30)

Inputs: data/difficulty/main/inputs (frozen; sha256 in results/difficulty/main_build/inputs_sha256.txt; check.json all_pass).
480,000 prompts x 5 responses = 2.4M records per model; 32 chunks per model (75,000 records each; chunks 0-19 TRAIN,
20-31 TEST); K10 runner/decoding; Gemma stops at <end_of_turn>.

1. Mac (after `kinit desai7@UPENN.EDU` + one Duo ssh login opening the ControlMaster):
   bash pilots/high_k/code/difficulty_main_stage.sh push
2. Betty space: `ssh betty 'quota -s; du -sh ~/mife/repo/data ~/mife/repo/pilots/high_k/data'`. Generation output is
   about 1-2 GB per model; the space guard waits above data/difficulty/main/betty/env/max_gb (default HK_MAX_GB 1.5):
   `echo 8 > ~/mife/repo/data/difficulty/main/betty/env/max_gb` if the quota allows, else fetch between waves.
3. Smoke (one chunk, 200 records), from ~/mife/repo:
   sbatch --export=ALL,HK_HF_CACHE=$HOME/mife/hf/hub,MAXREC=200 --array=0 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b
4. Full generation (needs Nicky's direct approval in the thread):
   sbatch --export=ALL,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-31%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b
   sbatch --export=ALL,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-31%8 pilots/difficulty_main/code/difficulty_main.sbatch gen llama
   sbatch --export=ALL,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-31%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma9b
   (K10 submitted models one after another with --dependency=afterany:<previous job>; all three at once is also fine
   if the fair-share allows 24 tasks.)
5. Features (K10 features.py; ~80 KB per prompt per model, ~38 GB per model): only after generation, and only with
   fetch-and-clear between chunks, because Betty home is 50 GB:
   sbatch --export=ALL,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-31%4 pilots/difficulty_main/code/difficulty_main.sbatch feat gemma2b
6. Fetch: bash pilots/high_k/code/difficulty_main_stage.sh fetch (sha256-checked). Timed-out chunks: resubmit that
   array index (ledgers resume).

## TEST all-subsets expansion (added 2026-11-30 ~12:00 ET, Nicky: "I want the extra pairings for test")

K10 parity (pilots/high_k/PRESPEC.md, "TEST expansion"). A separate input set; the frozen main inputs, their sha256 and
the queued/smoke-tested main jobs are untouched, so the main arrays can be submitted independently.
- What: each of the 12 TEST pools gets every size-k subset its chains miss (k = 2..8: 35, 110, 200, 242, 200, 110, 35 =
  932), so with the chains all 1,023 subsets exist. Orderings: K10's adopted 2k Williams rows (2, 6, 8, 10, 12, 14, 16).
  Code is identical to K10 build.py (test_expansion / williams_rows checked equal on 5 random orders, all 3 modes).
- Size: 9,250 prompts per TEST task x 72 tasks = 666,000 prompts; x 5 = 3,330,000 records per model (about 1.4x the
  main build), 45 chunks of 74,000. Run name difficulty_main_a_testexp_20261130 (own seeds). No API spend (built from
  the frozen pools.jsonl; subsets of a judge-accepted pool need no new judging).
- Build on the Mac (worktree root; reads data/difficulty/main/inputs/pools.jsonl, verifies its sha256 first):
    PYTHONPATH=src:.pydeps python -m mife.difficulty.mainbuild expand
    PYTHONPATH=src:.pydeps python -m mife.difficulty.mainbuild tokenize --test-expansion --model gemma2b   # + llama, gemma9b
    PYTHONPATH=src:.pydeps python -m mife.difficulty.mainbuild check --test-expansion                      # all_pass
    (cd data/difficulty/main/inputs_testexp && shasum -a 256 *) > results/difficulty/main_build/testexp_inputs_sha256.txt
- Stage: DM_INPUTS=data/difficulty/main/inputs_testexp DM_OUT=data/difficulty/main/betty_testexp \
    bash pilots/high_k/code/difficulty_main_stage.sh push
  then on Betty: mkdir -p ~/mife/repo/data/difficulty/main/betty_testexp/env and set its max_gb (the space guard sees
  only its own output dir, so keep main + expansion caps under the free quota, e.g. 4 + 4).
- Generate (needs Nicky's direct approval in the Betty thread, like the main arrays):
    sbatch --export=ALL,DM_INPUTS=data/difficulty/main/inputs_testexp,DM_OUT=data/difficulty/main/betty_testexp \
      --array=0-44%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b
  (llama: add HK_HF_CACHE=$HOME/mife/hf/hub; then gemma9b). Fetch with the same DM_* prefix on the stage script.
- Features for these prompts (~80 KB/prompt/model, ~53 GB per model) only in fetch-and-clear waves, as for the main set.
- All expansion prompts are TEST: generating them is allowed (as in K10); reading their labels/features is not, until a
  TEST prespec is frozen and Nicky says go.

## HANDOFF (2026-11-30 ~06:30 ET) - for anyone resuming

- Repo / branch: github.com/nikeshdesai111/manyifeval_claude_code_starter, branch `difficulty-dataset`
  (Mac worktree: ~/Documents/manyifeval_difficulty). Frozen build = commit b317022; later commits only add the
  (not adopted) hard-reasoning rewrite, the Gemma download fallback in difficulty_main.sbatch and this note.
- Build inputs (Mac): ~/Documents/manyifeval_difficulty/data/difficulty/main/inputs/ (498 MB; sha256 list in
  results/difficulty/main_build/inputs_sha256.txt; check.json all_pass). Tasks: data/difficulty/tasks_main/<seed>/.
  Not adopted rewrite: data/difficulty/tasks_main_v2hard/ (kept for the record only).
- Betty: login.betty.parcc.upenn.edu, user desai7, repo ~/mife/repo. Staged (sha256-verified 2026-11-30):
  ~/mife/repo/data/difficulty/main/inputs/ and code in ~/mife/repo/pilots/difficulty_main/code/
  (generate.py, features.py, difficulty_main.sbatch). Outputs go to ~/mife/repo/data/difficulty/main/betty/
  (space-guard cap set: env/max_gb = 8; home quota 50 GB, 36.5 GB used on 2026-11-30).
- Weights: llama from HK_HF_CACHE=$HOME/mife/hf/hub; Gemma downloaded per job (HF token ~/mife/hf/token).
- Smoke tests submitted 2026-11-30 (200 records, chunk 0): gemma2b job 11390449, llama job 11390450.
  Check: `squeue -u desai7`; logs ~/mife/repo/logs/mife-diffmain_<job>_0.out; output under
  data/difficulty/main/betty/generations/<model>/. Pass = "DONE gen <model> chunk 0" and 200 records.
- Still to run, only after Nicky types "approved: submit" (from ~/mife/repo, `bash -lc` so sbatch is on PATH):
    sbatch --export=ALL --array=0-31%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b
    sbatch --export=ALL,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-31%8 pilots/difficulty_main/code/difficulty_main.sbatch gen llama
    sbatch --export=ALL --array=0-31%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma9b
  The smoke chunk 0 records are kept by the resumable ledger (generate.py skips done records).
  Time limit 1 h per chunk (75,000 records); resubmit any timed-out index (check squeue first).
- Fetch: on the Mac, `bash pilots/high_k/code/difficulty_main_stage.sh fetch` (sha256-checked).
- Features (K10 features.py; ~80 KB/prompt/model, ~38 GB/model > Betty free space): after generation, in waves
  (`--array=0-7%4` ... feat <model>), fetch each wave to the Mac and clear the fetched heavy files on Betty
  (keep index_*.parquet as commit markers, as K10 did) before the next wave. Not yet started.
- Verification afterwards: frozen checkers difficulty-checkers-v1 (Gemma cut at <end_of_turn>); TEST (seeds with
  split = test in data/difficulty/main/split.json, chunks 20-31) stays sealed until a TEST prespec is frozen.
- Caveats to carry into the paper: rule levels are the calibrated manipulation (rule_levels_final). Task level is a
  designed, writer-labelled factor (task_levels_v2m: validity-only judge gate); GPT-5.5 strict audit 13% (4/30)
  level fidelity (results/difficulty/main_tasks_audit_gpt55.json); hard-reasoning rewrite did not improve it
  (results/difficulty/rewrite_hard_spotcheck.json); task-strength test: no effect of task level on violation.
- Spend: OpenRouter about $2.2 tonight (writing 0.75, compat ~0.1, audit 0.61, rewrite + spot check ~0.7);
  account credit left about $2.
