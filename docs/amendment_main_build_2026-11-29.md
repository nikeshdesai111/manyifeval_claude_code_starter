# Amendment: difficulty-controlled main build (draft, 2026-11-29)

Status: DRAFT plan. Main-build design delegated by Nicky ("do whatever you think is best given the deadline ... make it
as robust as you can"). No main task writing and no Betty jobs have started. Final report due Mon Dec 7, so generation
and the feature pass must finish by about Dec 3-4.

## Fixed inputs
- Rules: `configs/difficulty/rule_levels_final.yaml` (12 types, sha256 be572735...be0f0, frozen 2026-11-29).
- Tasks: task_levels_v2b, length-matched (240 words +-10%; distractors 0/4/8; reasoning 1/3/5). For comparison seeds,
  task_levels_v2c (sequential elimination) applies only if its test passes (see below).
- Seeds: the 40 main seeds in `data/difficulty/seeds.parquet` (role = seed; 39 WildChat, 1 Dolly), 8 domains x 5 task
  types, with strict auto-replacement (next-ranked candidate, same cell, unused user, cosine < 0.85; the v1 log).
- Models and decoding: K10 (`pilots/high_k/code/models.yaml`): Gemma-2-2B-it, Llama-3.1-8B-Instruct, Gemma-2-9B-it,
  vLLM BF16, temperature 0.6, top-p 0.9, max 2,048 new tokens, 5 responses per prompt; Gemma stops at <end_of_turn>
  (id 107) via `extra_stop_token_ids` (pilot rule, K10 behaviour otherwise unchanged).

## Design: variant (a)
K10 structure without the TEST all-subsets expansion: per seed group, 6 tasks share one 10-rule pool; 10 cyclic chains
with prefixes k = 1..9 plus the full pool at k = 10; K10's COA orderings (coa_rows); 2,500 configurations per task.

| Option | Seeds | Split | Prompts / model | Responses / model | Generation GPU-h | Features GPU-h |
|---|---|---|---|---|---|---|
| Main (v2c passes) | 40 | 24 TRAIN / 16 TEST (3/2 per domain) | 600,000 | 3,000,000 | 37.0 | 10.0 |
| Fallback (v2c fails): drop comparison | 32 | 20 / 12 (or 16 / 16) | 480,000 | 2,400,000 | 29.6 | 8.0 |

Pair coverage with rule_levels_final (all 66 type pairs in >= 2 TEST and >= 1 TRAIN pools), simulated:
24/16 OK (TRAIN pools per type 16-22, TEST 10-15, TEST per type x level 3-5); 20/12 OK (13-18, 8-11, 2-4);
16/16 OK (10-15, 10-15, 3-5); 24/8 OK but TEST per type x level only 1-3 (not recommended).
For the fallback, 20/12 keeps more TRAIN data per probe; 16/16 gives the most even TEST cells. Proposed: 20/12,
stratified by domain (3 TRAIN / 1 TEST in 4 domains, 2 / 2 in the other 4), balancing task types.

## Order of work (proposed timeline)
1. Comparison test (v2c, pc03b + pc05d, cap $3.50): decides 40 vs 32 seeds.
2. Task writing for the main seeds (needs an OpenRouter top-up: about $62 for 32 non-comparison seeds, +$16-32 for 8
   comparison seeds if v2c passes, +about $6 for pool compatibility judging; range $70-135). About 4-8 h, resumable,
   with a per-step spend cap.
3. Split (domain-stratified, task-type balanced), split-aware pool sampling with the compatibility judge (whole-pool
   redraws, logged), pair-coverage check; freeze the split and pools.
4. Build prompts with K10's build code (chains, COA), tokenize for all 3 models, context check (refuse truncation),
   K10's matched_check.py; freeze inputs with sha256.
5. Betty generation: one array per model, chunks sized for a 1 h limit (shorter queue waits): 32 chunks per model
   (about 94,000 responses, about 26 min for Llama per chunk), 8 concurrent tasks (`%8`), TRAIN chunks first.
   No-wait estimate: about 37 GPU-h (40 seeds), so about 5-6 h wall at 8 concurrent; queue waits of 6-14 h were seen
   on 2026-11-28/29, so submitting by Dec 1-2 is needed for a Dec 3-4 finish.
6. Pre-generation feature pass (K10's features.sbatch): one forward pass per prompt per model, 5 hidden-state rows
   plus max attention over each rule span, BF16, eager attention; about 10 GPU-h; can run in parallel with generation
   per model.
7. Verify every rule in every response (the frozen checkers, difficulty-checkers-v1; Gemma responses cut at
   <end_of_turn> as in K10), fetch with sha256, TRAIN-side probing with the V2 recipe; TEST stays sealed until a TEST
   prespec is frozen and Nicky says go.

## Analysis factors recorded per prompt
seed_id, domain, task_type, mechanism (distractors / reasoning), task_level (designed; length-matched), rule types and
designed levels (rule_levels_final), k, position, chain/subset/COA ids, token counts. The task-strength test found no
rule-violation effect of task level (pre-registered rule failed for both mechanisms), so task level is kept as a
designed factor and reported, with length matched by design.

## Risks
- Task writing acceptance is about 36-57% per seed attempt; thin cells (prioritisation, event organizing, shopping)
  can run out of candidates; fallback within a cell follows SEED_SELECTION.md (next task type in the rotation only for
  pilot seeds; for main seeds a hand-written seed marked "authored", as in the plan).
- Betty queue delays dominate the timeline.
- position has a single type (postscript) in rule_levels_final, so it appears in most pools (36 of 40 at 24/16).

## Addendum 2026-11-30: TEST all-subsets expansion restored
Nicky asked for K10's extra TEST pairings ("I want the extra pairings for test in the dataset here too"). Added as a
separate input set (`data/difficulty/main/inputs_testexp/`, `mainbuild expand`), built from the frozen pools with K10's
code (932 extra subsets per TEST pool, 2k Williams orderings): 666,000 TEST prompts, 3.33M records per model. The frozen
main inputs (b317022) are unchanged. Commands: `docs/main_build_betty_runbook.md`, "TEST all-subsets expansion".
