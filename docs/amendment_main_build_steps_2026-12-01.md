# Amendment: step-task rebuild of the difficulty main dataset (2026-12-01)

**Status:** ADOPTED by Nicky in chat on 2026-12-01 at 13:07 ET ("sure go ahead with this"). It was written before any response for this rebuild existed. It supersedes the paused build b317022 for generation. That build's inputs stay frozen and are not deleted.

## What changes and why

1. **Tasks.**
   - **Old:** each group had 6 tasks, distractors and reasoning × easy / medium / hard (task_levels_v2m, writer-labelled).
   - **New:** each group has **3 reasoning tasks**, built by `steptasks.py` at **2, 12 and 20 dependent steps**.
   - **How the new tasks are written:** Claude (this Claude Code session) wrote number-free wording templates for each main seed scenario, in `configs/difficulty/step_tasks_main/<seed>.yaml`. Code draws every number and assembles every level. The checks are the pilot's: template slots, no digits or number words, numbers in the expected order, word band, and length spread ≤ 10%. Claude is not an evaluated model.
   - **Why distractors were removed:** Nicky decided this on 2026-11-30 at 13:48 and 13:57, after the pre-registered task-strength test failed. The distractor effect was −2.2 pp [−6.1, +1.5] and in the wrong direction for both Gemmas.
2. **Levels 2 / 12 / 20: a deviation from the step-strength pre-registration.**
   - The pre-registered level rule (`configs/difficulty/step_strength_test.yaml`) chose **s20** as hard, which gives final levels {2, 6, 20}.
   - We use {2, 12, 20} instead: in the pilot, s06 could not be told apart from s02 (raw violation 43.0% vs 42.9%), while s12 sat between (44.5%) and s20 was 46.2%.
   - All three levels were piloted. Nothing above 20 steps is used, since that would be untested.
3. **The step-strength pilot did NOT meet its pre-registered success rule.** We report it as failing. Pilot results (jobs 11405028/29/30, 2026-11-30, analysed 2026-12-01):
   - **Primary effect**, adjusted s20 − s02: +3.26 pp, 90% CI [1.58, 4.67]. This is below the 5 pp threshold, but the interval is above 0. Without the response-token covariate: +2.57 [0.97, 4.19].
   - **Per model:** Llama +6.71 [3.08, 10.52] (passes); Gemma-9B +3.82 [1.23, 5.34]; Gemma-2B −1.27 [−5.0, 2.46].
   - **Manipulation check (accuracy):** Gemma-2B 1–5% at every level, i.e. at the floor. Gemma-9B 68 / 45 / 38 / 48% and Llama 60 / 43 / 48 / 50% across s02 / s06 / s12 / s20, which is not monotone. Response length is flat.
   - **Raw violation by rule level, s02 → s20:** easy 33.4 → 34.3, medium 45.5 → 49.2, hard 49.9 → 55.0.
   - **Decision (Nicky):** go ahead with the rebuild anyway. Task step level is a designed factor with a modest, significant pilot effect, and it is to be presented as weaker than rule difficulty.
4. **Pools, split, chain orders and rules are unchanged.** `--reuse-pools data/difficulty/main/inputs/pools.jsonl` keeps the frozen pools exactly: rules, levels, split 20 / 12, and the seeded chain orders. The script checks the file's sha256 against the committed `results/difficulty/main_build/design_summary.json`.
   - **The pool compatibility judge is not re-run.** The pools were judged against the old tasks. The rules are surface formatting rules whose satisfiability does not depend on the task's content, and the pilot paired all 36 rule instances with step tasks without any infeasibility problem. There is also no OpenRouter budget left (about $2).
5. **Everything else is as in the frozen build and K10:**
   - 10 cyclic chains plus the full pool, with K10's COA orderings, 2,500 configurations per task;
   - the TEST all-subsets expansion with 2k Williams orderings;
   - prompt format and rule spans, tokenization (refuses truncation);
   - the same models and decoding, 5 samples per prompt;
   - TRAIN chunks first, and TEST sealed.

## Verification before staging (2026-12-01, cloud workspace)
- `configs/difficulty/step_tasks_main/*.yaml` (32 seeds) are written by `scripts/difficulty/make_step_specs_main.py`. All 32 pass `steptasks` at levels 2 / 12 / 20:
  - no failures and no task dropped;
  - one final answer per seed across levels;
  - exactly L relative items at level L (test `test_main_specs_build_at_rebuild_levels`).
- Tasks are 248–447 words, and the length spread across a seed's levels is ≤ 8.2%. They are longer than the frozen tasks (about 240 words), as in the step-strength pilot.
- Real tasks + the frozen `pools.jsonl` (sha256 bd9e5ac8… = the committed design_summary), run through `design_stage(--steps, --reuse-pools)`:
  - the split reproduces exactly;
  - the pools and chain orders are identical to the frozen build;
  - 240,000 prompts (150,000 TRAIN / 90,000 TEST), 2,500 per task, 80,000 per step level, pair coverage 66 / 66;
  - `expand`: 333,000 TEST prompts, 9,250 per task.

  Parquet I/O was stubbed in that workspace, so tokenization and `check` run only on the Mac (`build_steps_main.sh`).

## Sizes

| Input set | Prompts | Records per model (×5) | Chunks | Records per chunk |
|---|---|---|---|---|
| `data/difficulty/main/inputs_steps` | 240,000 (150,000 TRAIN / 90,000 TEST) | 1,200,000 | 16 | 75,000 |
| `data/difficulty/main/inputs_steps_testexp` | 333,000 (TEST only; 9,250 per TEST task) | 1,665,000 | 23 | ~72,400 |

Each set has its own version and run name (`difficulty_main_steps_20261201`, `difficulty_main_steps_testexp_20261201`), so the sample seeds differ from the frozen build. Outputs go to their own Betty folders, so nothing is mixed with the paused build.

## Commands

**Mac** (difficulty worktree, after `git pull`):

```bash
bash scripts/mac/build_steps_main.sh                    # tasks, design, tokenize x3, check, expand, tokenize x3, check
git add results/difficulty/main_build_steps && git commit -m "Step rebuild inputs frozen" && git push
DM_INPUTS=data/difficulty/main/inputs_steps          DM_OUT=data/difficulty/main/betty_steps         bash pilots/high_k/code/difficulty_main_stage.sh push
DM_INPUTS=data/difficulty/main/inputs_steps_testexp  DM_OUT=data/difficulty/main/betty_steps_testexp bash pilots/high_k/code/difficulty_main_stage.sh push
```

**Betty:** first the smoke tests (200 records, chunk 0, all three models, including Gemma-9B, which the frozen build never smoke-tested). From `~/mife/repo`:

```bash
E=ALL,DM_INPUTS=data/difficulty/main/inputs_steps,DM_OUT=data/difficulty/main/betty_steps,MAXREC=200
sbatch --export=$E --array=0 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b
sbatch --export=$E,HK_HF_CACHE=$HOME/mife/hf/hub --array=0 pilots/difficulty_main/code/difficulty_main.sbatch gen llama
sbatch --export=$E --array=0 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma9b
```

**Pass:** each log (`logs/mife-diffmain_<job>_0.out`) ends with `DONE gen <model> chunk 0`, and each model has 200 records under `data/difficulty/main/betty_steps/generations/<model>/`.

Then the full arrays, **only after Nicky approves** (main set first, then the expansion):

```bash
E=ALL,DM_INPUTS=data/difficulty/main/inputs_steps,DM_OUT=data/difficulty/main/betty_steps
sbatch --export=$E --array=0-15%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b
sbatch --export=$E,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-15%8 pilots/difficulty_main/code/difficulty_main.sbatch gen llama
sbatch --export=$E --array=0-15%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma9b
E=ALL,DM_INPUTS=data/difficulty/main/inputs_steps_testexp,DM_OUT=data/difficulty/main/betty_steps_testexp
sbatch --export=$E --array=0-22%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b
sbatch --export=$E,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-22%8 pilots/difficulty_main/code/difficulty_main.sbatch gen llama
sbatch --export=$E --array=0-22%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma9b
```

**Disk:** the Betty home quota is 50 GB, with about 37 GB used on 2026-11-30. Each generation job has a space guard (`env/max_gb`). Fetch finished outputs to the Mac (`DM_INPUTS=... DM_OUT=... difficulty_main_stage.sh fetch`) and clear them on Betty between waves if space runs low. The old smoke outputs under `data/difficulty/main/betty/` can be fetched and removed first.

## Verification of responses (added 2026-12-01)

`src/mife/difficulty/verifymain.py` runs the frozen checkers (`difficulty-checkers-v1`) on every included rule of every fetched response, one row per response × rule, with no outcome-based exclusions.
- Gemma text is cut at the first `<end_of_turn>`, and the cut is flagged per row.
- Empty responses and responses that hit the 2,048-token cap are flagged, not dropped.
- A response generated twice keeps its first copy, and the duplicate is reported.

It reads TRAIN only by default. `--split test` is for use after the TEST prespec and Nicky's "go". The expansion set is TEST-only, so it requires `--split test`. On the Mac, after `fetch`:

```bash
for m in gemma2b llama gemma9b; do PYTHONPATH=src:.pydeps ~/Documents/manyifeval_claude_code_starter/.venv/bin/python -m mife.difficulty.verifymain --steps $m; done
```

The output goes to `data/difficulty/main/betty_steps/verification/<model>_train.parquet`, plus a summary JSON: counts, completeness against the worklist, file hashes, and TRAIN violation rates by type.

## Analysis plan changes

- Task level is now `s02` / `s12` / `s20` (the numeric step count is recorded per task).
- The task-level estimands use these levels. Rule level × step level is the planned interaction (the pilot hint above), estimated on TRAIN first. TEST stays sealed until its prespec is frozen.
