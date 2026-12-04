# K10 held-out TEST pre-specification (Objective 1, Llama-3.1-8B-Instruct and Gemma-2-2B-it)

Written and hashed on 2026-11-27, before any K10 TEST label, feature or prediction is read.
Authorisation: Nicky in the project thread, 2026-11-27 16:24 UTC ("go, you have my approval for this"), after asking at
16:21 UTC to unseal the 22 TEST groups. Design: `pilots/high_k/PRESPEC.md` (K10, k = 1..10). Code: `src/mife/k10paper/`.

## Fixed before TEST is opened

1. **Predictors.** The V2 recipe is copied unchanged to `src/mife/k10paper/recipe_k10.yaml` (hash recorded in
   `results/k10_paper/v2/recipe_recorded.json` before selection). It uses 15 per-type ridge-logistic heads, the same
   penalty grids, the same tie rule and the same sparse-type fallback (50 / 50 / 5 groups). It allows one boundary
   expansion, runs a layer search over five rows (Llama 8/12/16/24/33; Gemma-2B 7/10/13/20/27), and applies the
   incremental rule for comparisons 5-8. Everything is selected by grouped 5-fold CV on the 50 S3 TRAIN groups
   (`results/cv_s3/folds.json`). The selected settings are then refitted once on all 50 TRAIN groups. The refitted heads
   are saved and hashed before any TEST feature is loaded, and nothing is retuned afterwards.
2. **Comparisons.**
   - Primary: 1 B1->H1, 2 B2->H2, 3 B2->A2, 4 H2->A2.
   - Secondary: 5 B1->B1+H, 6 B2->B2+H, 7 B2->B2+A, 8 B2+H->B2+H+A.
   - Positive values favour the candidate.
3. **TEST set.** The 22 S3 TEST groups and every TEST prompt in the K10 manifest: 165,000 chain prompts plus 610,500
   all-subsets expansion prompts, 775,500 prompts and 4,526,940 prompt-rule rows per generator. Each prompt has 5
   responses, scored with the official ManyIFEval verifiers (`pilots/high_k/code/verify.py --split test`). No response
   or prompt is excluded because of its outcome.
4. **TEST features.**
   - Hidden states and max attention come from the same K10 feature pass (Betty CUDA, BF16, eager attention).
   - Prompt and rule embeddings come from the frozen BGE-M3 encoder (same pinned revision and settings).
   - Structure columns are built as on TRAIN.
   - Standardisation and rule-embedding bases come from the TRAIN refit only.
5. **Evaluation 1.**
   - Metrics: NLL per response-rule outcome is primary, with probabilities clipped to [1e-6, 1-1e-6]. Brier, AUROC and
     ECE are also reported; ECE uses ten bins at the deciles of each predictor's TRAIN out-of-fold predictions.
   - Uncertainty: a paired 22-pool cluster bootstrap with B = 10,000 and seed 20261203, giving percentile 95% intervals
     that are pointwise and unadjusted. The t(21) jackknife and leave-one-pool-out results are sensitivity checks.
   - Per-type and fixed-vs-parameterised breakdowns follow the paper.
6. **Evaluation 2.** The paper's estimands and weights (mife.eval_s3) are kept for four matched contrasts:
   - Position: all slot pairs within an exact (group, task, subset, target) context.
   - Strict append: k -> k+1, where the larger order begins with the smaller one.
   - Strict companion replacement: exactly one slot differs.
   - Task: the same configuration under the group's three tasks.

   Each contrast reports noise-adjusted RMS with the binomial floor for n = 5, signed effects, and the Delta-MSE skill of
   predicted versus observed changes. Weights are equal per k or transition, then per pool, task, context and
   comparison. Matches are built from manifest metadata before any outcome is read. Position cells weight each order by
   1 / (number of orders placing the target in that slot). Under a COA this equals the paper's 1/(k-1); it also handles
   the 2k Williams orders of the expansion subsets.
7. **Factor E.** Terciles come from the TRAIN k = 1 violation rate per type. TEST rates and RMS are summarised within
   each tercile.

## Deviations already declared (unchanged)

- Near-COA orders at k = 6 and 10.
- Williams orders on the expansion subsets.
- Gemma-2B replaces Qwen3-8B.
- 5 responses per prompt instead of 20.
- Features computed on CUDA.
- Gemma-2-9B is not included (its run is still in progress).

## After opening TEST

Any code fix made after TEST is read is logged with its date and reason in `results/k10_paper/prespec/CHANGES.md`. No
predictor, setting, metric or weighting is changed because of a TEST result. The TRAIN-CV exhibits stay available as a
secondary record.
