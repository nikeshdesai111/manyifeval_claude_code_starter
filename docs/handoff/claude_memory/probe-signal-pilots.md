---
name: probe-signal-pilots
description: 2026-11-25 pilot plan to strengthen probe signal; key finding that letter_frequency drives most of the attention (A2) gain
metadata:
  type: project
  modified: 2026-11-25T18:50:01.189Z
---

On 2026-11-25 Nicky's professor asked for quick pilots that could show a stronger probe-over-baseline signal. Plan doc: https://claude.ai/artifact/QSv3UW1oSgRXCYLaXspCse ("Pilot plan: finding a stronger probe signal").

Key non-obvious finding (from saved per-type tables, exploratory): keywords:letter_frequency carries ~71-76% of the A2-over-B2 NLL gain on S3 TEST and 74-83% on TRAIN OOF; excluding it, H2 -> A2 is slightly negative. Hidden-state gains are broader. Eval 2: attention is significantly worse than B2 at forecasting position/append changes.

Superseded order (pre 19:05): P1 difficulty/uncertainty-band reanalysis (no outcome-based filtering), P2 forgot vs attempted-wrong relabel (statistic vs per-task no-rule distribution), P3 distractor text (new small generation), P4 position-corrected attention, P5 rule x task interaction, P6 ~1B model (Llama-3.2-1B), P7 harder pools.

**Why:** The paper needs a story stronger than small pooled gains.
**How to apply:** Run pilots on S3 TRAIN grouped CV only; new generations need an amendment and Nicky's sign-off; check the doc for thresholds before reading results.

Update 2026-11-25 19:05: plan rebuilt around ONE question (Nicky + professor: prompts too easy): does the probe-minus-B2 gap grow with difficulty? Validity checks first (V1 letter_frequency feasibility, V2 verifier-quirk label cleaning, V3 with/without letter_frequency), then D1 existing axes (k, position, tercile, B2 risk band), D2 forgotten vs attempted under load (Nicky's TRAIN buckets exist; Qwen forgetting rises with k/position), D3 k=6 then 8-10, D4 distractors, D5 1B/3B/8B, D6 harder pools. Position-corrected attention and rule x task decomposition demoted.

Update 2026-11-25 19:30: Nicky's rule: all exploration goes in pilots/<name>/ inside the repo; never modify existing files/results/code. Up-to-date repo with data is /Users/nickydesai/Documents/manyifeval_claude_code_starter on MacBook-Pro-10 (~/manyifeval_claude_code_starter is a stale Nov 21 copy without data). OOF preds: results/v2_s3/predictions/{gen}/obj1/{pred}.parquet (column `selected`). The device VM lacks pyarrow and has no pip network; stage files to the cloud and analyse there. Slice search results in pilots/slice_search/: Llama number_bullet_lists (B2 at chance, H2 0.73, replicates; Qwen states equally good) and Qwen quotation (B2 0.63, H2 0.79, own > other model +0.03).

Update 2026-11-25 19:55 (2:55 PM ET): Nicky: compare within a model only, never Llama vs Qwen. Pre-registered TEST check of Llama bullets (pilots/slice_search/prespec_test_bullets.md) NOT confirmed: H2-B2 AUROC +0.084 [-0.005,+0.214], p=0.067 (perm 0.105), 11 pools. Qwen quotes (TRAIN) wins on NLL/AUROC/Brier/ECE, p<=0.003; TEST check for quotes not yet authorised. Page: https://claude.ai/artifact/VSfeduuaFjEpKDiw6QziB5

Update 2026-11-25 20:15 (3:15 PM ET): Qwen quotes TEST check CONFIRMED (prespec_test_quotes.md): H2-B2 AUROC +0.123 [+0.046,+0.172]; Llama quotes on TEST +0.059 [+0.027,+0.118]. Forgotten-vs-attempted came back negative (other thread): probes win on botched execution. Recommended story: format rules (ManyIFEval categories formatting + beginning_ending) show probe > B2 in both models on TRAIN (Llama +0.038, Qwen +0.051 AUROC); other rules no gain for Llama. Proposed next: pre-registered TEST check of format vs other family (awaiting Nicky's go-ahead).

Update 2026-11-25 20:48 (3:48 PM ET): Distractor pilot (D4) PAUSED by Nicky before anything ran: first establish a general format-rule signal. Proposal on hold: 10 TRAIN groups (2/fold, >=2 format types), 1 task, all 246 COA configs, 0/1k/4k distractor = 7,380 prompts/model. Local MLX ~333 (Llama)/231 (Qwen) tok/s, so 3 completions ~6.5-7 h/model; Betty 10 completions <1 h gen/model, features must stay MPS. Only final refit heads are saved (results/v2_s3/models), not fold heads, so OOF scoring would need a fold refit.

Update 2026-11-25 21:30 UTC: Distractor pilot generation QUEUED on Betty (Nicky approved). pilots/distractors/ (PRESPEC.md = pass criterion; code/build.py, generate.py, distractors.sbatch, stage.sh). Groups g08 g28 g40 g42 g09 g46 g34 g41 g12 g31; 7,380 prompts/model, 73,800 records/model, 4 chunks. Jobs: Llama smoke 11248253, Llama full 11248260_[0-3], Qwen full 11248261_[0-3] (afterok smoke). Start estimate ~2026-11-26 22:23 Betty time. Betty has no HF token: Llama uses home weights (no MIFE_NODELOCAL_WEIGHTS), Qwen node-local. Features+analysis wait for the format-rule TEST check. Fetch: bash pilots/distractors/code/stage.sh fetch llama|qwen; check: python pilots/distractors/code/generate.py check <model>.

Update 2026-11-25 ~22:15 UTC: Violation-count distribution (of 20 completions per prompt x rule), TRAIN: Llama 55% never / 5% always / 19% in 0.2-0.8; Qwen 76% / 4% / 8.5%. TEST same. Middle mass concentrated in Llama paragraphs/bullets/placeholders (~40%), Qwen number_words/capital_word/bullets (17-23%). Tables: pilots/slice_search/tables/viol_summary.csv, viol_hist.csv.

Update 2026-11-26 06:00 UTC: Distractor generation DONE + verified (pilots/distractors/data/verification/). Raw format-viol d0/d1k/d4k: Llama 23.2/25.1/27.2% (placeholders, quotation rise), Qwen 7.9/5.8/6.2% (falls -> likely fails PRESPEC check 1). Run-main MPS extractor OOMs at 4k tokens; pilot "lean" hook mode (final-token attention row only) is bit-identical on d0/d1k checks, 7.5-9 s/prompt at d4k, ~44 GB. Nicky chose Llama-only extraction (~6.4 h, started ~06:00 UTC); Qwen features not extracted. Next: analyze.py fold-head refit + PRESPEC criterion for Llama.
Update 2026-11-26 06:30 UTC: Distractor pilot FAILS PRESPEC check 1 in both models (group bootstrap, 10 groups): format viol d4k-d0 Llama +3.96 [-2.80,+10.37], Qwen -1.77 [-4.58,+0.35]. Only Llama placeholders rise (+14.0 [+0.6,+27.2]); quotation in 1 group only. Tables pilots/distractors/tables/manipulation_check.csv. Llama extraction (code/extract.py) not started; awaiting Nicky's choice (recommended: stop and write up).
Update 2026-11-26 14:35 UTC: Nicky chose "stop and write it up" for distractors. README at project files pilots/distractors/README.md (not yet copied into the Mac repo; device commit tool was unavailable). No features extracted. Distractor pilot closed as Fail.
