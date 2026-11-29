---
name: high-k-pilot
description: k=1..10 MAIN dataset; submitted on Betty 2026-11-26 (job IDs inside), Gemma-2-2B -> Llama-8B -> Gemma-2-9B
metadata:
  type: project
  modified: 2026-11-26T20:38:28.223Z
---

pilots/high_k/ (project files + repo branch claude/project-thread-sb613c; Mac gets code via git fetch, not base64
relay). PRESPEC.md holds the design. Nicky's MAIN dataset: exactly the original (chains, COA, 72 groups, S3 split,
V2 recipe, comparisons 1-7, Eval 1/2) with 10 rules instead of 5. Qwen dropped. 5 completions/prompt.

Design facts:
- At most 10 compatible types fit; each group keeps its 6 frozen rules plus 4 new code-default ones (D3 feasibility).
- Chain orderings k(k-1); k=6,10 stacked Williams near-COA (orderings_k6_k10.json). TEST gets ALL C(10,k) subsets;
  the extra subsets use 2k Williams orderings (Nicky 18:59), chains keep COA.
- Per model 1,150,500 prompts (TRAIN 375,000; TEST chains 165,000; extras 610,500); 5.75M responses.
  ~72 GPU-h gen + ~19 features for all models. Gemma decoding T0.6/top-p 0.9.
- Features on Betty CUDA, 5 layers at depths .25/.375/.5/.75/1.0 (Nicky 19:57): rows gemma2b 7/10/13/20/27, llama
  8/12/16/24/33, gemma9b 11/16/21/32/43; A1max + sum over 10 slots. ~160 GB total, streamed to Mac.
- Gate M1: per-rule violation rate k 8-10 minus k 1-3 >= +3 pp, CI lower bound > 0, per model.

Betty: no writable project storage; home only (~50 GB). Weights download per job to node-local disk using
~/mife/hf/token (valid since 2026-11-26). HK_MAX_GB=1.5 space guard (checked at job start only). Ledgers
(done_*/index_*.parquet) stay on Betty so resume works after stage.sh sync deletes verified heavy files.
Old 10.5 GB Betty copies deleted by Nicky 20:37 UTC 2026-11-26 after md5 match.

SUBMITTED 2026-11-26 20:40 UTC, all --kill-on-invalid-dep=yes: smoke gen 11274994, smoke feat 11274995, check
11275180 (smoke_check.sbatch, afterok both; not yet committed), G1 11275181 / F1 11275182 gemma2b (arrays 0-47, %6/%2),
G2 11275183 / F2 11275184 llama, G3 11275185 / F3 11275186 gemma9b; every job also needs the check.
Mac sync loop every 15 min -> pilots/high_k/data/sync.log;
needs Nicky to run caffeinate -dims &.
Smoke PASSED 2026-11-26 ~21:00 UTC (gen 6,288 tok/s, feat 0.02 s/prompt). Limits: G1 1:30, F1/F2 1:00, F3 1:15, G2/G3 2:00 (resize from G1). Output cap now runtime file pilots/high_k/data/env/max_gb = 6; guard waits to time limit - 15 min. Sync loop every 5 min.
2026-11-27 ~09:15 UTC: gemma2b gen+features DONE (48/48 each); chunk0 redo passed. Llama running (F2/F3 throttle lowered to 3: llama features ~82 KB/prompt hit the 6 GB cap). Mac loops detached (PIDs in data/loops.pid).
FINAL gemma2b step 1 (2026-11-27, TRAIN 1.875M resp, 2000 group draws): M1 +14.52 pp (13.04-16.12) PASS; +2.40 pp/rule; Tables tables/gemma2b_step1_*.csv. FINAL llama step 1: M1 +8.89 pp (7.65-10.12) PASS, +1.45 pp/rule, 14.4% k1 -> 27.3% k10; truncation up to 1.8% at k10; k10 position mild U. Tables llama_step1_*.csv. Betty in-flight cap lowered to 4 GB, sync every 90 s. Next: gemma9b step 1. 2026-11-27 14:47 UTC: llama 48/48 gen+feat done; gemma9b G3/F3 started ~14:30 UTC; Betty home 40/50 GB.
MATCHED check (matched_check.py, uncommitted; tables {model}_matched_*.csv): design exactly balanced (each rule equally at every k) so M1 = matched-cell diff. Same rule at position 1, k10-k1: gemma2b +21.3 pp (18.8-23.7), llama +15.1 (13.2-17.0). Run for gemma9b too.

**Why:** Nicky 2026-11-26 wants more rules per prompt as the key experiment.
**How to apply:** keep TEST sealed; report results per model as they finish. See [[pilot-working-rules]],
[[rule-task-grid-pilot]].
gemma9b BUG: ran with stop_token_ids [1] only (no 107 <end_of_turn>), so 99.8% of responses end with literal "<end_of_turn>"; fix = cut at the first marker at verify time (gemma9b only, logged in PRESPEC); raw step 1 (+5.85 pp) is invalid. CLEANED gemma9b step 1: M1 +8.65 pp (7.52-9.79) PASS, +1.45 pp/rule, 10.7% k1 -> 23.3% k10; pos-1 matched +15.0 pp; k10 position falls 25.7%->20.8%. G3 48/48 done 2026-11-27.
