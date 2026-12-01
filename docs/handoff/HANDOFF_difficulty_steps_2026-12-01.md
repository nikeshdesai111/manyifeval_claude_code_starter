# HANDOFF: difficulty dataset, step-task rebuild (status 2026-12-01 16:55 ET)

This is for a fresh Claude Code session helping Nicky run the full Betty generation of the step-task difficulty dataset. **Read all of it before doing anything.** The repo is `nikeshdesai111/manyifeval_claude_code_starter`, branch **`difficulty-dataset`** (latest commit f2e3f92 or later).

On the Mac:
- Worktree: `~/Documents/manyifeval_difficulty`.
- Python: the shared `.venv` at `~/Documents/manyifeval_claude_code_starter/.venv/bin/python`.
- Use `PYTHONPATH=src:.pydeps`.

---

## 1. Where things stand (verified)

| Step | Status |
|---|---|
| Rebuild designed and adopted (Nicky, 2026-12-01 13:07) | done: `docs/amendment_main_build_steps_2026-12-01.md` |
| 32 scenario templates written, all checks pass | done: `configs/difficulty/step_tasks_main/` |
| Mac build (`scripts/mac/build_steps_main.sh`) | done: **ALL CHECKS PASS**; summaries committed in `results/difficulty/main_build_steps/` (f2e3f92) |
| Inputs staged to Betty (sha256 verified) | done: `~/mife/repo/data/difficulty/main/inputs_steps` and `inputs_steps_testexp`; code in `~/mife/repo/pilots/difficulty_main/code/` |
| Smoke tests (200 records, chunk 0) | done: jobs 11441096 / 97 / 98, all COMPLETED |
| **Full generation, main set** | **NEXT** (section 4) |
| Fetch + verify + clear | after the main set |
| Full generation, TEST expansion set | after the main set has been fetched and cleared |
| Hidden-state features (`feat` mode) | later, separate step |

### Design in one paragraph

- 32 groups (WildChat seed scenarios, 8 domains × 4 task types), split 20 TRAIN / 12 TEST.
- Each group has 3 reasoning tasks, built in code at **2 / 12 / 20 dependent steps** (task levels `s02` / `s12` / `s20`). Each level asks for the same final value (a clock time or a running total).
- Distractor tasks were dropped. Each group has one frozen 10-rule pool, from the difficulty-graded catalog `rule_levels_final.yaml`: 12 types × easy / medium / hard.
- K10 structure: 10 cyclic chains + the full pool, COA orderings, **2,500 configurations per task** → **240,000 prompts** (150k TRAIN / 90k TEST).
- TEST expansion: all 1,023 subsets with 2k Williams orders → **333,000 extra TEST prompts** (9,250 per TEST task).
- Models: gemma2b, llama (Llama-3.1-8B-Instruct) and gemma9b at pinned revisions. 5 samples per prompt; temperature 0.6, top_p 0.9, 2,048 new tokens. Gemma stops at token 107 (`<end_of_turn>`).

### Build check (results/difficulty/main_build_steps/*_check.json)

| | inputs_steps | inputs_steps_testexp |
|---|---|---|
| Final check (`all_pass`) | true | true |
| Prompts | 240,000 | 333,000 |
| Records per model (×5) | 1,200,000 | 1,665,000 |
| Chunks | 16 (75,000 records each) | 23 (~72,400 each) |
| Longest prompt + 2,048 new tokens | 3,005 (< 4,096) | 2,976 |

TRAIN chunks come first; spans match k.

### Smoke results (Betty, 2026-12-01 ~16:15)

| Model | Records | Empty | Hit 2,048 cap | Mean output tokens | EOT in text | Load s | tok/s (200 concurrent) | Projected min per 75k chunk | GB per model (main set) |
|---|---|---|---|---|---|---|---|---|---|
| gemma2b | 200 | 0 | 0 | 798 | 0 | 61 | 18,814 | 54 | 2.0 |
| llama | 200 | 0 | 1 | 799 | 0 | 41 | 12,690 | 79 | 2.3 |
| gemma9b | 200 | 0 | 0 | 727 | 0 | 70 | 9,859 | 93 | 2.1 |

The projections are pessimistic: generation uses up to 512 concurrent sequences, and 200 do not fill the GPU.

---

## 2. Two settings that MUST change for the full run

1. **Time limit.** `difficulty_main.sbatch` has `#SBATCH --time=01:00:00`. Llama and Gemma-9B chunks could exceed 1 h. Pass **`--time=02:00:00`** on the sbatch command line; it overrides the header, and 2 h worked for the step-strength pilot jobs.
   - Chunks are resumable: shards of 2,500 records plus `done_*.parquet` ledgers. A timed-out index can simply be resubmitted.
2. **Disk cap (space guard).**
   - `generate.py` waits when `generations/` + `features/` in the output folder exceed `env/max_gb`. Without that file the cap is `HK_MAX_GB`, which the sbatch defaults to **1.5 GB**.
   - The main set produces ~6.4 GB, so set `data/difficulty/main/betty_steps/env/max_gb` to 8 **before submitting**.
   - Betty home quota is 50 GB (36.5 GB used on 2026-11-30). `quota` is not installed: use `df -h ~` and `du -sh ~/mife`.
   - If less than ~9 GB is free, do not submit. Free space first (old paused-build items under `~/mife/repo/data/difficulty/main/`: `inputs`, `inputs_testexp`, `betty/`), only with Nicky's OK, or use a smaller cap and fetch in waves.
   - The expansion set (~8.9 GB) runs **after** the main set has been fetched to the Mac and its shards removed on Betty.

---

## 3. Rules for the assistant

- **Ask Nicky before anything on Betty that submits jobs, deletes files or moves data.** He runs Betty commands himself: Claude's sandbox cannot ssh to Betty, and Duo 2FA is required.
- **TEST is sealed.** Never read TEST responses or labels: no `verifymain --split test`, no TEST rates or summaries, until a TEST prespec is frozen (sha256) and Nicky says "go". TRAIN-only checks are fine. The expansion set is TEST-only.
- **Frozen inputs.** Do not rebuild, re-tokenize or edit `inputs_steps*`, `pools.jsonl` or the tasks. The old paused build (`inputs`, `inputs_testexp`, b317022) stays frozen and is not deleted on the Mac.
- **Logging.** Keep a running log of every request in `docs/handoff/SESSION_LOG_new_account.md` (branch `claude/results-page-v2`), or start a new dated log, and push it.
- Replies to Nicky: plain, outcome first, short.
- Commit and push only with Nicky's go-ahead. **Never bypass git hooks** (`-c core.hooksPath=/dev/null` was refused before).
- Never commit the HF token (it lives on Betty at `~/mife/hf/token`).

---

## 4. Commands, in order

### 4a. Submit the main set (on Betty; Nicky runs these)

```bash
cd ~/mife/repo
df -h ~ ; du -sh ~/mife
mkdir -p data/difficulty/main/betty_steps/env && echo 8 > data/difficulty/main/betty_steps/env/max_gb
E=ALL,DM_INPUTS=data/difficulty/main/inputs_steps,DM_OUT=data/difficulty/main/betty_steps
sbatch --time=02:00:00 --export=$E --array=0-15%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b
sbatch --time=02:00:00 --export=$E,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-15%8 pilots/difficulty_main/code/difficulty_main.sbatch gen llama
sbatch --time=02:00:00 --export=$E --array=0-15%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma9b
```

- About 60 GPU-hours in total, up to 8 chunks per model at once.
- Gemma downloads its weights to node-local disk in every job (the HF token is at `~/mife/hf/token`). Llama uses `~/mife/hf/hub`.

### 4b. Monitor (on Betty)

```bash
squeue -u desai7                                   # PD = pending, R = running; _[i] is the array index
sacct -j <jobid> --format=JobID,State,Elapsed,ExitCode | grep -v -E "\.(ex|ba)"
tail -3 logs/mife-diffmain_<jobid>_<index>.out     # each finished chunk ends with: DONE gen <model> chunk <index>
grep -l "space guard" logs/mife-diffmain_*.out     # jobs waiting on the disk cap
```

- **TIMEOUT:** resubmit that index (`--array=<i>`) with the same command. It continues from the ledgers.
- **space guard exit:** fetch + clear (4d), then resubmit.

### 4c. Completeness check (on Betty, before clearing anything)

```bash
cd ~/mife/repo && source scripts/betty/env.sh && mife_activate
for m in gemma2b llama gemma9b; do
  python pilots/difficulty_main/code/generate.py check $m --inputs-dir data/difficulty/main/inputs_steps --outputs-dir data/difficulty/main/betty_steps
done
```

**Pass:** for each model, `records == expected == 1200000`, and `duplicates`, `missing`, `outside_worklist` and `seed_mismatch` are all 0, with one settings hash. `empty` and `hit_max_tokens` are reported, not failures.

### 4d. Fetch to the Mac, then clear on Betty

On the Mac (GlobalProtect VPN on; use the system kinit, because conda's kinit writes a cache that macOS ssh can't read):

```bash
/usr/bin/kinit desai7@UPENN.EDU
cd ~/Documents/manyifeval_difficulty
DM_INPUTS=data/difficulty/main/inputs_steps DM_OUT=data/difficulty/main/betty_steps bash pilots/high_k/code/difficulty_main_stage.sh fetch
```

`fetch` rsyncs everything and checks every file's sha256 against Betty. Silence means success; `set -e` stops on any mismatch.

**Only after a clean fetch, and with Nicky's OK**, remove the shards on Betty. Keep the `done_*.parquet` ledgers, so nothing is regenerated:

```bash
cd ~/mife/repo && find data/difficulty/main/betty_steps/generations -name 'shard_*.parquet' -delete
```

### 4e. Verify rules on the Mac (TRAIN only)

```bash
cd ~/Documents/manyifeval_difficulty
for m in gemma2b llama gemma9b; do PYTHONPATH=src:.pydeps ~/Documents/manyifeval_claude_code_starter/.venv/bin/python -m mife.difficulty.verifymain --steps $m; done
```

- This writes `data/difficulty/main/betty_steps/verification/<model>_train.parquet` (one row per response × rule; frozen checkers `difficulty-checkers-v1`; Gemma text cut at `<end_of_turn>` and flagged) plus `<model>_train_summary.json`.
- The summary records `n_responses` vs `expected_responses` (TRAIN = 150,000 prompts × 5 = 750,000), empty / cap-hit / EOT counts and TRAIN violation rates by type.
- Run the tests too: `PYTHONPATH=src:.pydeps .venv/bin/python -m pytest tests/difficulty/test_verifymain.py tests/difficulty/test_mainbuild.py tests/difficulty/test_steptasks.py`.

### 4f. TEST expansion set (after 4d has cleared space)

On Betty:

```bash
cd ~/mife/repo
mkdir -p data/difficulty/main/betty_steps_testexp/env && echo 10 > data/difficulty/main/betty_steps_testexp/env/max_gb
E=ALL,DM_INPUTS=data/difficulty/main/inputs_steps_testexp,DM_OUT=data/difficulty/main/betty_steps_testexp
sbatch --time=02:00:00 --export=$E --array=0-22%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b
sbatch --time=02:00:00 --export=$E,HK_HF_CACHE=$HOME/mife/hf/hub --array=0-22%8 pilots/difficulty_main/code/difficulty_main.sbatch gen llama
sbatch --time=02:00:00 --export=$E --array=0-22%8 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma9b
```

- Check completeness as in 4c (`--inputs-dir .../inputs_steps_testexp --outputs-dir .../betty_steps_testexp`, expected 1,665,000).
- Fetch as in 4d with `DM_INPUTS=data/difficulty/main/inputs_steps_testexp DM_OUT=data/difficulty/main/betty_steps_testexp`.
- **Do not verify these** until the TEST prespec exists (`verifymain --steps --test-expansion --split test` is for later).

### 4g. Hidden-state features (later)

Use the same sbatch with `feat` instead of `gen` (`features.py run`). Check memory and time with a smoke run first (`MAXREC=200 --array=0`). It is not needed to start generation.

---

## 5. Known gotchas

- **Betty login:** "Permission denied (publickey,gssapi-with-mic)" means no valid Kerberos ticket. Use `/usr/bin/kinit desai7@UPENN.EDU`, then `/usr/bin/klist`, with GlobalProtect on.
- **ssh + sbatch from the Mac:** a plain `ssh host "sbatch ..."` gets a non-login shell, where Slurm is not on PATH. Use `ssh host 'bash -lc "..."'`, or log in and run the commands there.
- **git push from the Mac worktree:** the local branch tracks another upstream (`claude/project-thread-sg1u0u`). Use `git pull --rebase origin difficulty-dataset && git push origin HEAD:difficulty-dataset`.
- The Mac link Claude has is a sandboxed Linux VM. It has no pyarrow, no macOS `.venv`, no route to Betty, and git does not work there. Claude can read and write files in `~/Documents/manyifeval_difficulty` but cannot run the build or ssh. Nicky runs commands in his own Terminal; computer use cannot type into Terminal.
- The awkwardness K10 jobs (`mife-awk`, branch `claude/awkwardness`) are a separate project; do not mix them up with `mife-diffmain` jobs.

---

## 6. Caveats to keep in mind (all in the amendment)

- **The step-strength pilot did not meet its pre-registered 5 pp gate.** s20 − s02 = +3.26 pp, 90% CI [1.58, 4.67]. By model: Llama +6.7 (passes), Gemma-9B +3.8, Gemma-2B −1.3 (it is at the accuracy floor: 1–5% correct). Accuracy is not monotone in steps (s20 > s12). Nicky chose to go ahead and report task step level as a weaker factor than rule difficulty.
- **Levels 2 / 12 / 20 deviate** from the pilot's own level rule, which chose 2 / 6 / 20. s06 ≈ s02 in the pilot (43.0% vs 42.9% violations).
- **The pool compatibility (LLM) judge was not re-run** for the new tasks. The rules are surface formatting, and the pilot paired all 36 rule instances with step tasks without problems.
- Claude wrote the task wording (templates; numbers drawn by code). No second human or model review has happened yet.
- **Planned analysis:** rule level × step level is the interaction of interest (pilot hint: s02 → s20 adds +0.9 / +3.7 / +5.1 pp for easy / medium / hard rules). Estimate it on TRAIN first; TEST only after its prespec.

## 7. Key files

| What | Where |
|---|---|
| Amendment (design, deviation, commands, verification) | `docs/amendment_main_build_steps_2026-12-01.md` |
| Step-task generator / templates / template writer | `src/mife/difficulty/steptasks.py`, `configs/difficulty/step_tasks_main/`, `scripts/difficulty/make_step_specs_main.py` |
| Main build (`--steps`) | `src/mife/difficulty/mainbuild.py` |
| Response verification | `src/mife/difficulty/verifymain.py` |
| Rule checkers (frozen) | `src/mife/difficulty/checkers.py`, `text.py`, `configs/difficulty/rule_levels_final.yaml` |
| Mac build script | `scripts/mac/build_steps_main.sh` |
| Betty runner / staging | `pilots/high_k/code/difficulty_main.sbatch`, `generate.py`, `features.py`, `difficulty_main_stage.sh` |
| Build summaries and sha256 lists | `results/difficulty/main_build_steps/` |
| Older runbook (paused build; HANDOFF section) | `docs/main_build_betty_runbook.md` |
| Pilot pre-registration and analysis | `configs/difficulty/step_strength_test.yaml`, `src/mife/difficulty/stepstrength.py` |
| Earlier context (other chats) | claude.ai Project "NEW": `claude/RUNNING_LOG.md`, `_part2.md`, `_part3.md` |
