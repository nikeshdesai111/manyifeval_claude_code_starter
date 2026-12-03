# Rule-free responses for the difficulty awkwardness analysis

Implements section 9 of the draft difficulty TEST pre-specification
(`results/k10_paper/prespec/DRAFT_DIFFICULTY_TEST_PRESPEC_2026-12-02.md`, branch `claude/results-page-v2`): 20 responses
to each of the 96 step tasks with **no rules**, per model, then a continuous distance to compliance for every task × rule
pair and a reliability gate. Uses no rule-bearing response, label, feature or prediction, so it can run before the TEST
pre-specification is frozen. Generation reuses the main build's generator and Betty job unchanged.

| | |
|---|---|
| Tasks | 96 = 32 scenarios × s02 / s12 / s20 (`data/difficulty/main/inputs_steps/pools.jsonl`), task text only |
| Responses | 20 per task per model = 1,920 per model, 5,760 in all; one array chunk per model |
| Settings | identical to the main step build: pinned revisions, chat template (sha256-checked), T = 0.6, top-p 0.9, 2,048 new tokens, Gemma stops at token 107 |
| Seeds | `derive_seed("difficulty-rulefree", run, model, prompt, sample)` |
| Measures | `code/measures.py`: the checker's own quantity per type; d ≤ 0 exactly when the checker passes (checked on every row by `score.py`) |
| Gate | `code/gate.py`: split-half reliability of double-centred awkwardness on TRAIN, Spearman–Brown ≥ 0.70 |

## Run order

Mac, from the difficulty worktree root, `PY=~/Documents/manyifeval_claude_code_starter/.venv/bin/python`, `PYTHONPATH=src:.pydeps`:

1. `$PY pilots/difficulty_rulefree/code/build.py tasks`
2. `$PY pilots/difficulty_rulefree/code/build.py tokenize --model gemma2b` (then `llama`, `gemma9b`)
3. `$PY pilots/difficulty_rulefree/code/build.py check` → `check.json` with `all_pass: true`
4. Push inputs and code (sha256-checked):
   `DM_INPUTS=data/difficulty/rulefree/inputs DM_OUT=data/difficulty/rulefree/betty bash pilots/high_k/code/difficulty_main_stage.sh push`

Betty, from `~/mife/repo` — **each submission needs Nicky's OK**:

5. Gemma-2B: `sbatch --export=ALL,DM_INPUTS=data/difficulty/rulefree/inputs,DM_OUT=data/difficulty/rulefree/betty --array=0 pilots/difficulty_main/code/difficulty_main.sbatch gen gemma2b`
6. Llama (home weights): `sbatch --export=ALL,HK_HF_CACHE=$HOME/mife/hf/hub,DM_INPUTS=data/difficulty/rulefree/inputs,DM_OUT=data/difficulty/rulefree/betty --array=0 pilots/difficulty_main/code/difficulty_main.sbatch gen llama`
7. Gemma-9B: as step 5 with `gemma9b`.
8. Check: `python pilots/difficulty_main/code/generate.py check <model> --inputs-dir data/difficulty/rulefree/inputs --outputs-dir data/difficulty/rulefree/betty`

Mac:

9. Fetch: `DM_INPUTS=data/difficulty/rulefree/inputs DM_OUT=data/difficulty/rulefree/betty bash pilots/high_k/code/difficulty_main_stage.sh fetch`
10. `$PY pilots/difficulty_rulefree/code/score.py <model>` for each model
11. `$PY pilots/difficulty_rulefree/code/gate.py` → `results/difficulty/rulefree/reliability_gate.json`

Tests: `$PY -m pytest tests/difficulty/test_rulefree.py`.

Floor rules and gate minimum (owner sign-off 2026-12-03, `results/k10_paper/prespec/DRAFT_AWKWARDNESS_DISTANCE_GATE_SIGNOFF_2026-12-03.md` in the main checkout): `score.py` records per-response floor flags and floor shares; `gate.py` leaves floor instances out of the correlation, requires >= 60 non-floor TRAIN instances, and writes `floor_by_type.csv`. Use `gate.awkwardness_residual` for r_A in every later awkwardness analysis.
