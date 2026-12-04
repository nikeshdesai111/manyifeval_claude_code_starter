# Slice search: where does the text baseline fail and the probe succeed? (exploratory, 2026-11-25)

**Scope.** S3 TRAIN only (50 groups, 153,900 prompt–rule rows per model). Uses the saved grouped-CV out-of-fold predictions (`results/v2_s3/predictions/*/obj1/*.parquet`, column `selected`), so each prediction comes from a fold model that never saw that prompt's rule pool or tasks. TEST labels were dropped on read. Nothing in the existing results or code was changed.

**Metric.** AUROC over response × rule outcomes inside a slice (each prompt–rule contributes v violations and n − v passes). Within a slice the rule type (and, in the cell search, k and position) is fixed, so the baseline cannot win just by knowing which rule types are hard.

**Guard against cherry-picking.** The 50 groups were split into two random halves 20 times. Slices were chosen on half A and scored only on half B. The bootstrap intervals below resample the 50 groups (1,000 draws). They are computed after the types were named, so they are not adjusted for the selection; the half-split replication is the selection-honest check.

Predictors: B2 = text baseline (S+P+R, frozen BGE-M3); H2 = hidden state + rule text + structure; RCAP = A2 attention probe; H1 = hidden state + structure; XH1 = the same H1 recipe on the *other* generator's hidden states (same prompts, same labels). H1 − XH1 > 0 means the generator's own states know something the other model's states do not.

## Cell search (rule type × k × position)

| Model | Probe | Cells per half | Spearman of cell gaps, A vs B | Top-5 cells on A: gap on A → gap on B | Top-5 B gap > 0 |
|---|---|---:|---:|---|---:|
| Llama | H2 | 184 | 0.44 | +0.249 → +0.218 | 97% |
| Llama | A2 | 184 | 0.40 | +0.268 → +0.169 | 91% |
| Qwen | H2 | 140 | 0.39 | +0.218 → +0.094 | 94% |
| Qwen | A2 | 140 | 0.33 | +0.220 → +0.080 | 95% |

The top Llama cells are all `number_bullet_lists` (every k and position). The top Qwen cells are mostly `quotation` and `number_placeholders` (H2) and `letter_frequency` (A2).

## Rule-type level (all k and positions pooled)

| Model | Rule type | Violation rate | Structure only | B2 | H2 | A2 | H2 − B2 [95% CI] | Chosen on A (of 20) → held-out gap | Own − other model's states [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| Llama | number_bullet_lists | 28.2% | 0.597 | 0.580 | 0.731 | 0.720 | +0.151 [+0.093, +0.208] | 20 → +0.154 | −0.019 [−0.049, +0.009] |
| Qwen | quotation | 5.0% | 0.638 | 0.634 | 0.791 | 0.687 | +0.156 [+0.066, +0.213] | 16 → +0.142 | **+0.028 [+0.004, +0.044]** |
| Qwen | number_placeholders | 6.4% | 0.522 | 0.590 | 0.729 | 0.703 | +0.138 [+0.025, +0.244] | 11 → +0.108 | −0.025 [−0.048, −0.007] |
| Llama | existence | 8.7% | 0.397 | 0.441 | 0.542 | 0.439 | +0.100 [+0.007, +0.173] | 15 → +0.087 | −0.005 [−0.099, +0.079] |
| Llama | number_paragraphs | 50.4% | 0.491 | 0.693 | 0.742 | 0.745 | +0.049 [+0.021, +0.097] | own−other chosen 16 → +0.052 | **+0.053 [+0.010, +0.095]** |
| Qwen | letter_frequency | 31.7% | 0.315 | 0.610 | 0.695 | 0.757 | +0.085 [+0.005, +0.167] | own−other chosen 10 → +0.053 | **+0.057 [+0.008, +0.113]** |

Context: on Llama overall, the other model's states (XH1, AUROC 0.805) beat Llama's own (H1, 0.774). On Qwen, its own states are slightly better (0.803 vs 0.792).

## Notes on the two clearest slices

- **Llama, bullet count.** The baseline is no better than structure alone (it is at chance inside most cells), while the probe reaches about 0.73–0.81. The failure is driven by the task: the per-task violation rate ranges from 0% to 98%, and in Nicky's breakdown these are mostly "bulleted every list item" over-counts. Qwen's hidden states predict Llama's failures just as well, so this is an LLM-reads-the-task-better-than-the-text-embedding result, not Llama-specific self-knowledge.
- **Qwen, wrap in quotes.** The baseline is again at structure level (0.63), the probe reaches 0.79, and Qwen's own states beat Llama's on the same prompts. In Nicky's breakdown, 91% of these failures are "attempted": the quote is opened and never closed, or text follows it. Violation is higher when a title (10.7% vs 3.6%) or bullet-list rule (8.8% vs 3.2%) is also in the prompt.

## Files

- `code/`: `load.py` (assembly of OOF predictions and TRAIN labels), `slice.py` (cell search), `an.py` (half-split replication), `typecheck.py` (type-level selection on A, scored on B), `boot.py` (group bootstrap and the quotation companion check).
- `tables/cells_type_k_position_by_half_20splits.csv`: every cell × half × split with AUROC and NLL for each predictor.
- `tables/candidate_types_auroc_bootstrap.csv`: the type-level table above.
