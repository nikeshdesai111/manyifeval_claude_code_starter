# Main build feasibility (2026-11-29, read-only; no paid calls, no Betty jobs)

## Inputs measured
- OpenRouter balance: $7.15 left (credits $65, used $57.85).
- v2b task writing (fresh seeds, from data/difficulty/logs/openrouter_calls.jsonl): 11 attempts, 4 accepted (36%);
  $1.14 per attempt, $3.15 per accepted seed. Comparison seeds 0/4 accepted; non-comparison 4/7, $1.93 per accepted seed.
- Main seeds: 40 (39 WildChat, 1 Dolly); 8 per task type, so 8 are comparison seeds.
- Generation throughput: measured K10 run summaries (pilots/high_k/data/generations/*/run_summary_*.json, ~48 runs per
  model), scaled by v2b's longer responses (task-strength Betty jobs: 391 / 472 / 331 mean output tokens vs K10's
  278 / 365 / 269): seconds per response gemma2b 0.0116, llama 0.0165, gemma9b 0.0163; plus ~1 min start-up per chunk.
  The task-strength jobs themselves (2,940 responses in 3.9 / 5.3 / 6.1 min wall) are dominated by model load and are
  not used for scaling.
- Feature pass: 0.02 s per prompt per model (K10 prespec estimate; no local feature run summaries were found).

## Sizes and Betty GPU-hours (3 models)

| Variant | Prompts / model | Responses / model | Generation GPU-h | Features GPU-h | Total GPU-h | Pair coverage (66 pairs) |
|---|---|---|---|---|---|---|
| Full K10-identical: 24/16, TEST all-subsets expansion, 5 responses | 1,488,000 | 7,440,000 | 94.1 | 24.8 | 118.9 | holds (24/16) |
| (a) no TEST expansion | 600,000 | 3,000,000 | 39.4 | 10.0 | 49.4 | holds (pools unchanged) |
| (b) (a) + 3 responses | 600,000 | 1,800,000 | 24.6 | 10.0 | 34.6 | holds |
| (c) (a) with 24 seeds, 14/10 | 360,000 | 1,800,000 | 24.6 | 6.0 | 30.6 | holds (also 12/12) |
| (d) (a) with 10 configurations per k per task | 24,000 | 120,000 | 3.9 | 0.4 | 4.3 | holds (pools unchanged) |

Per-model generation GPU-h (full): gemma2b 24.7, llama 34.9, gemma9b 34.5. Variant (d) is read as 10 configurations
per k (100 per task instead of 2,500); its position and companion balance would need a new COA subset design.

Pools per type with rule_levels_final (12 types): 24/16 → TRAIN 16-22, TEST 10-15, TEST per type x level 3-5;
14/10 → TRAIN 9-13, TEST 6-9, TEST per type x level 2-3; 12/12 → TRAIN 8-11, TEST 8-11, TEST per type x level 2-4.

## Task writing for the 40 main seeds (projection)
- 32 non-comparison seeds at $1.93 per accepted seed: about $62 (range about $50-100 for 36-57% acceptance).
- 8 comparison seeds: 0 of 4 accepted under v2b, so the cost is unbounded unless the reasoning definition changes.
  With a workable definition, perhaps $2-4 each, about $16-32.
- Pool compatibility judge: about $6.
- Total about $85-135, against a $7 balance.
- Candidate exhaustion risk: at about 36-57% acceptance per attempt, thin cells (prioritisation, event organizing,
  shopping) have only a seed plus up to 2 spares and may run out, as shopping/comparison did.

## Timing
Wall-clock on Betty is set by the queue, not the GPU-hours: the task-strength jobs waited ~6 h and the confirmation
round's Gemma 9B waited ~14 h. At 8 concurrent tasks with no waiting, variant (a) is ~6 h and the full design ~15 h.
