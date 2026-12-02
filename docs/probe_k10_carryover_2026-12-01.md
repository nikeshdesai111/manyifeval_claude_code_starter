# Difficulty step-task build: probes, CV and analyses carried over from K10 (2026-12-01)

Status: **code ready and tested on synthetic data; nothing has been run on real difficulty data** (generation is still
queued on Betty). TEST (12 groups) stays sealed: no TEST features are decoded, no TEST label is read, and every TEST
loader refuses until `results/difficulty/prespec/DIFFICULTY_TEST_PRESPEC.md` exists with a matching `.sha256` and the
owner has said "go".

Code: `src/mife/difficulty/probe/` (fitting), `.../probe/ev/` (Evaluations 1 and 2, design tables, figures),
`.../probe/cards/` (results-page cards A–D), `.../probe/run_eval.py` (driver). Source of the carried-over code:
`src/mife/k10paper/` and `pilots/results_page_v2/` on branch `claude/results-page-v2` (the code behind the K10 results
page, https://claude.ai/artifact/3ivGJVSs7uo7u9SKV6v5rH). As K10 was a re-pointed snapshot of V2, this is a re-pointed
snapshot of K10.

## 1. What is identical to K10

| Piece | K10 | Here |
|---|---|---|
| Feature pass | `features.py` on Betty CUDA, HF eager, BF16, batch 1; final-token hidden state at 5 rows; max attention over each rule span, every layer x head; BF16 bits | the same file (`pilots/high_k/code/features.py`, only `--inputs-dir/--outputs-dir` added), same rows: Llama 8/12/16/24/33, Gemma-2B 7/10/13/20/27, Gemma-9B 11/16/21/32/43 |
| Prompt / rule embeddings | frozen BGE-M3 (pinned), full prompt and each exact rule text | same encoder and code |
| Structure block | k, position, companion counts per type, prompt tokens, target span tokens, distance to final token | same columns (12 types instead of 15) |
| Heads | one ridge-logistic head per rule type, summed binomial NLL on (violated, compliant) of 5 responses | same |
| Tuning | structure penalty 10 (fixed); prompt and rule grids 1e2..1e7; pooled OOF log loss; tie rule; sparse-type fallback 50/50/5 groups; one boundary expansion; layer search (H1 + structure) reused for H1/H2/B1+H/B2+H; incremental rule (baseline frozen, added block tuned with "off") for B1+H, B2+H, B2+A, B2+H+A | `recipe_difficulty.yaml` = `recipe_k10.yaml` with only gemma9b's rows listed and the folds line changed; recorded (sha256) before selection |
| Comparisons | 1 B1→H1, 2 B2→H2, 3 B2→A2, 4 H2→A2 (primary); 5 B1→B1+H, 6 B2→B2+H, 7 B2→B2+A, 8 B2+H→B2+H+A | same |
| Evaluation 1 | NLL (primary), Brier, AUROC, ECE (TRAIN-OOF decile bins); paired pool bootstrap (B = 10,000, seed 20261203); t / leave-one-pool-out sensitivity; per type | same |
| Evaluation 2 | matched contrasts built from metadata: position (balanced orders), strict append, strict one-companion swap, task swap; noise-adjusted RMS; signed effects; Δ-MSE skill | same |
| Results-page cards | failure by k; A position (last/first/ends vs middle, per-type permutation, sign-flip + Holm); B append (clean curve, former-last split, slopes); C companion (permutation, exact pair tests, BH); D task (permutation, interaction, distribution); probe decompositions | same scripts |

## 2. What changes, and why

| K10 | Difficulty | Reason |
|---|---|---|
| 50 TRAIN / 22 TEST pools, folds `results/cv_s3/folds.json` (5 x 10) | 20 TRAIN / 12 TEST seed groups (`data/difficulty/main/split.json`), folds `results/difficulty/cv/folds.json` (5 x 4) | the difficulty split. Fold rule (metadata only, before any label): each of the 4 task types has 5 TRAIN groups, so each fold gets one group per task type, in a seeded order (seed 20261201) |
| 15 IFEval rule types, 5 "fixed" | 12 difficulty types, each with easy / medium / hard instances | the catalog. No type is "fixed", so K10's fixed-vs-parameterised breakdown is replaced by the designed rule level |
| task family (6 families; 3 tasks per pool from 3 families) | task step level s02 / s12 / s20 (3 tasks per group, same scenario) | the three tasks of a group differ only in step level, so card D's task contrast is exactly a step-level contrast |
| Factor E: terciles of the TRAIN k = 1 rate | designed rule level (easy/medium/hard) and step level | difficulty is designed, not inferred |
| — | `REF_design` reference = structure + one-hot step level + one-hot rule level | answers whether a probe beats knowing the designed difficulty; not part of the eight comparisons |
| — | `ev/levels.py`: rate grid rule level x step level; rule-level contrasts; step effects matched on the exact rule configuration, per rule level; the interaction (hard − easy) x (s20 − s02); Δ-MSE of predicted step shifts by rule level | the interaction of interest named in the step amendment (section 6 of the handoff) |

Design facts to keep in mind (same as K10 TRAIN, not a porting error): on TRAIN, strict appends exist only for
1→2 … 4→5 and 7→8, 8→9, and strict one-companion swaps only at k = 2, 3, 5, 6, 7; K10 TRAIN has the same gaps. Full
step coverage comes from the TEST all-subsets expansion, as in K10.

Inherited solver note: the ridge solver stops at 200 Newton steps; in K10 about 0.3% of fits (Llama 50 / 14,025,
Gemma-2B 43 / 16,350) ended there and were flagged in `fits.jsonl`. The same flag is kept and the share will be reported.

## 3. Run order (real data)

On Betty (each submission or deletion needs Nicky's OK; handoff section 3):

1. Generation (running: jobs 11457527 / 28 / 29), then handoff 4c (check on Betty), 4d (fetch to the Mac, then clear
   generation shards on Betty).
2. Feature smoke, one per model, 200 prompts (feature memory/time check, as K10):
   `sbatch --time=02:00:00 --export=ALL,DM_INPUTS=data/difficulty/main/inputs_steps,DM_OUT=data/difficulty/main/betty_steps,MAXREC=200 --array=0 pilots/difficulty_main/code/difficulty_main.sbatch feat gemma2b`
   (llama adds `,HK_HF_CACHE=$HOME/mife/hf/hub`).
3. Full feature pass, `--array=0-15%8 ... feat <model>`. Features are about 31 / 82 / 63 KB per prompt (Gemma-2B /
   Llama / Gemma-9B: 5 hidden rows in BF16 plus max and sum attention per layer x head x 10 slots), about 42 GB for
   the 240,000 main-set prompts against roughly 12 GB free on Betty, so run the Mac
   copy-back loop at the same time (it deletes verified `hidden_*` / `attn_*` on Betty and keeps the `index_*` ledgers):
   `DM_INPUTS=data/difficulty/main/inputs_steps DM_OUT=data/difficulty/main/betty_steps nohup bash scripts/mac/difficulty_sync_loop.sh >> data/difficulty/main/betty_steps/sync_loop.log 2>&1 &`
   TEST prompts are included in the pass (pre-generation, no labels), as in K10, but are not decoded until the prespec.

On the Mac (`PY=~/Documents/manyifeval_claude_code_starter/.venv/bin/python`, `PYTHONPATH=src:.pydeps`):

4. Labels: `$PY -m mife.difficulty.verifymain --steps <model>` (TRAIN only).
5. Feature blocks: `$PY -m mife.difficulty.probe.features structure llama,gemma2b,gemma9b`; `... features bge`
   (BGE-M3, 150,000 TRAIN prompts); `... features hidden <model>` for each model.
6. Selection: `$PY -m mife.difficulty.probe.run_cv <model>` per model (records the recipe on first use; base round,
   boundary expansion, incremental, comparison 8). Writes `results/difficulty/probe/v2/`.
7. Analyses: `$PY -m mife.difficulty.probe.run_eval` (TRAIN). Tables in `results/difficulty/probe/tables/` and
   `.../cards/`, figures in `.../figures/`.
8. TEST, later: write and hash the TEST prespec, `cv.freeze(<model>)` (refits + hashes), owner "go", decode TEST blocks,
   `predict.py`, then `MIFE_DPROBE_SPLIT=test` for steps 7.

## 4. Tests

`tests/difficulty/test_probe.py` (folds frozen and balanced, TEST loaders refuse, TRAIN loaders only TRAIN, recipe =
K10 recipe, task pairs are step contrasts, contrast arithmetic, exact BF16 decode, recipe record guard).
End-to-end synthetic run (`mife.difficulty.probe.synth`, scratch folder only): decode → selection → evaluation → cards.
