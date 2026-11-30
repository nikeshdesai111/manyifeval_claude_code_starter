# Judge validation outcome and audit-design cost (2026-11-29, from logs; no new paid calls)

## Validation (same 88 GPT-5.5 task-judge requests; gate: agreement >= 85%, cheap accepts GPT-rejects <= 10%)
| Judge | Calls | Tasks | Agreement | Cheap accepts GPT rejects | Cheap / GPT accept rate | Cost | Gate |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b, low | 88 | 528 | 57.2% | 77% | - | $0.07 | FAIL |
| gpt-oss-120b, high (stopped) | 24 (18 truncated) | 36 | 55.6% | 16/16 | - | $0.07 | FAIL |
| deepseek-v3.2 | 88 | 528 | 49.6% | 74.7% | 74.8% / 49.1% | $0.17 | FAIL |
| qwen3-235b-a22b-2507 | 69 of 88 (19 hit the key limit) | 414 | 51.9% | 77.7% | 79.5% / 50.2% | $0.16 | FAIL |
gpt-5.4-mini and gemini-3.8-flash were not run: the OpenRouter key's total limit ($50) was reached during the Qwen run.
Validation spend in this chain: $0.39 (cap $1.50).

## Cost per writing attempt (measured profile: writer 6.5 calls, 23.4k prompt / 69.9k completion; judge 3.6 calls)
- Haiku 5.5 writer: $0.037 (list price; acceptance with Haiku as writer is untested).
- Judge per attempt: GPT-5.5 $0.395 (measured $0.110/call); Qwen3-235B $0.008; DeepSeek $0.007; gpt-5.4-mini ~$0.074 (list price, untested).

## 32 seeds
| Design | Attempts | Cost |
|---|---|---|
| Haiku writer + GPT-5.5 judge on everything | 56-89 (36-57% acceptance) | $24-38 |
| Haiku + Qwen judge + code checks, GPT-5.5 re-judges a random 15% | 40-43 (lenient judge, ~75-80%) to 56-89 | $4.2-9.3 |
| Same with gpt-5.4-mini as judge | 40-89 | $6.8-15 |
Pool compatibility judging is extra (about $6 with GPT-5.5; under $1 with a cheap judge).

## What the audit would show
With Qwen, P(GPT-5.5 rejects | Qwen accepts) = 0.502 x 0.777 / 0.795 = 0.49: about half of accepted tasks would fail
GPT-5.5's level definition (mostly count_correct, level_matches_definition, steps_dependent; per-check agreement 69-70%).
The 15% audit estimates that rate (about +-7 pp at ~64 tasks) but does not remove the bad tasks.
