# Sections 3–4 — draft v1 (2026-12-03)

Written in Writing mode against `paper/PAPER_OUTLINE.md` v2 and `PAPER_STRATEGY.md` v3. Markdown for review;
converts to LaTeX later. Figure and table numbers follow the outline. Claim ledger and review notes at the end.

---

## 3 Setup and controlled design

### 3.1 What is predicted

A prompt $x$ is a task description followed by an ordered list of $k$ instructions, one per line, in ManyIFEval's
format. Each instruction is a formatting or content constraint that a program can check, such as "use no commas",
"include at least three placeholders in square brackets" or "write fewer than 200 words". For a given model, the target is
the probability that a sampled response violates instruction $i$:

$$p_i(x) = \Pr_{y \sim \text{model}(\cdot \mid x)}\big[\, y \text{ violates } i \,\big].$$

We estimate $p_i(x)$ from five sampled responses, each scored by the instruction's official verifier, and a
forecast $q_i(x)$ must be made before any of them exists: from the prompt and one forward pass of the model over
it. The target is a probability because a single response is one draw from the risk that a decision made before
sampling would act on.

### 3.2 Separating four sources of risk

Whether an instruction is followed can depend on where it sits in the list, how many instructions surround it,
which instructions those are, and the task. In ordinary prompts these change together; in the released ManyIFEval
prompts, for instance, the $k$-th instruction is always appended last, so position, count and identity are
confounded. We build prompts in which each factor can be changed with everything else held fixed (Figure 2).

*Pools.* We group ManyIFEval's 216 tasks into 72 pools of three tasks, each from a different task family (our own
grouping, Appendix A). Each pool gets one set of ten exact instructions: ten mutually compatible instruction types,
each with parameters drawn from ManyIFEval's released generators.
The three tasks of a pool share these instructions, so the same instructions can be compared across tasks. Every
pool has a constructed response that passes all ten verifiers for each of its tasks, so every prompt is
satisfiable.

*Subsets.* With a pool's instructions labelled A–J in a random cyclic order, the prefixes of ten chains (A, AB,
ABC, …; B, BC, …) give the subsets of size $k \le 9$, and the full set gives $k = 10$. Each instruction appears
in exactly $k$ of the ten subsets at every $k$, and moving along a chain appends one instruction.

*Orders.* Each subset is shown in $k(k-1)$ orders in which every instruction occupies every slot equally often
and every ordered pair occupies every pair of slots once (a component orthogonal array; stacked Williams squares
at $k = 6$ and $10$, where none exists). A pool has 2,500 ordered lists, each shown with all three tasks; test pools
add all 1,023 subsets, each in $2k$ balanced orders, so any two instructions co-occur at every $k$.

*Matched contrasts.* From these prompts we form pairs that differ in one factor only, chosen from prompt metadata
before any outcome was read:

| Contrast | Held fixed | Varies |
|---|---|---|
| Position | task, $k$, target instruction, set of companions | the order; a slot's risk averages the orders that put the target there |
| Adding an instruction | task, the exact ordered first $k$ instructions | one instruction appended (not scored) |
| Companion | task, $k$, target and its slot, every other slot | exactly one companion instruction |
| Task | the exact ordered instruction list | the task (the pool's other tasks) |

The size of adding an instruction is reported on a position-balanced variant of this contrast, which compares
whole subsets and averages each instruction's risk over orders that keep it away from the first and last slots, so
the end-of-list effect does not enter (Appendix E).

### 3.3 Models, responses and split

Three open-weight instruction-tuned models, Llama-3.1-8B-Instruct, Gemma-2-2B-it and Gemma-2-9B-it, each answer
every prompt five times, with temperature 0.6, top-p 0.9 and at most 2,048 new tokens. These are Llama's
recommended settings; we use them for all three models because Gemma publishes none.¹ Every instruction in every response is scored by its official
verifier. We hold out 22 of the 72 pools as the test set and use the other 50 for training and model selection; no
task appears in both. This gives 375,000 training and 775,500 test prompts per model. Because prompts within a pool
share tasks and instructions, the pool is the independent unit for every interval in this paper (Section 4.5).

¹ Gemma-2-9B-it did not stop at its end-of-turn token under our generation settings; its responses are scored up
to the first end-of-turn marker, as declared before the test set was opened (Appendix G). Fewer than 0.5% of test
responses reach the token limit in any model; excluding them changes no result.

---

## 4 Predictors and evaluation

### 4.1 Predictors

Every predictor combines feature blocks computed from the prompt alone:

- **S**, structure: $k$, the target instruction's slot, which instruction types its companions are, prompt length,
  and the target's length and distance from the end of the prompt.
- **P**, prompt embedding: a frozen text encoder (BGE-M3) applied to the whole prompt.
- **R**, instruction embedding: the same encoder applied to the target instruction's text.
- **H**, hidden state: the model's own activation at the final prompt token, the position from which the first
  response token is sampled, at one layer.

The text baselines are B1 = S+P and B2 = S+P+R (the main baseline); the hidden-state probes H1 = S+H and H2 = S+R+H
(the main probe) replace the prompt embedding with the hidden state; B1+H and B2+H add the hidden state to a text
baseline; structure alone is the reference (Figure 2).

Each predictor is fitted as fifteen ridge-penalised logistic regressions, one per instruction type, on the
(violated, followed) counts of each prompt–instruction pair; instructions of one type but different parameters
share a head, so test instructions with unseen parameters can be scored. All predictors share the heads, the
structure block, the labels, the penalty grid, the folds and the selection rule; they differ in dimension and
source, and only H gets a search, over five depths from a quarter of the way through the model to the final layer.
Layer and penalties are chosen by 5-fold cross-validation over the 50 training pools, grouped by pool. The selected settings were refitted on all training
pools and frozen before any test outcome, feature or prediction was read.

### 4.2 Comparisons

We compare predictors in pairs, written comparator → candidate, with positive differences favouring the
candidate. The primary comparisons, fixed in the pre-specification, are B1 → H1 and B2 → H2, which replace the
prompt embedding by the hidden state; B2 → H2 is the main one, since both sides then also see the target instruction's text. Two
are secondary: B1 → B1+H and B2 → B2+H, which add the hidden state to a fixed text baseline and so ask whether it
carries information the text predictor lacks, the question of conditional probing \citep{hewitt2021conditional}.

### 4.3 Who breaks which instruction

Evaluation 1 scores each predictor's forecast against every test response–instruction outcome. The
pre-specified primary metric is the negative log-likelihood (NLL) per outcome; it includes the irreducible noise of
sampled responses, so we report differences between predictors and the structure-only reference. We also report
AUROC, the probability that a violated outcome receives a higher forecast than a followed one. Because instruction
types differ greatly in base rate, a predictor earns pooled AUROC simply by knowing the type; *within-type* AUROC,
computed separately for each type and averaged over the fifteen, removes that credit.

### 4.4 How risk shifts

Evaluation 2 asks whether a predictor tracks how an instruction's risk changes under each contrast of
Section 3.2. For a matched pair, skill is the reduction in mean squared error between the predicted and observed
change in the target's violation rate (Δ-MSE), relative to the comparator. Sampling noise in the observed changes
adds the same expected amount to both predictors' errors, since neither saw those responses, and cancels in the
difference. Pairs are weighted equally per $k$ (or appended step), then per pool, task and context.

To compare factors, we also report $R^2_{\text{true}}$, the share of the variation in shifts that a predictor
explains after the binomial sampling noise is removed from both the error and the variance (Appendix C). Unless
stated otherwise, it is computed among pairs with the same instruction type, the same contrast cell ($k$ and the
slots involved, or the appended step) and the same predicted risk, where predicted risk comes from B2's forecasts
rather than the outcomes. A factor's size is the noise-adjusted root-mean-square change in violation
probability, in percentage points: the typical true change regardless of sign, after removing sampling noise and,
for position, the variation between orders that put the target in the same slot.

### 4.5 Statistics and status of each result

All intervals are 95% percentile intervals from 10,000 paired bootstrap resamples of the pools (22 test, 50
training), with every quantity in an analysis using the same resamples; per-type estimates, some resting on 6–8
test pools, use delete-one-pool jackknife-t intervals. A test pre-specification, frozen on 2026-11-27 before the
test set was opened (with a dated addendum for Gemma-2-9B), fixed the predictors, comparisons, both evaluations and
the factor sizes; its intervals are read pointwise, with Holm and Benjamini–Hochberg adjustments as a check. We label every result as **pre-specified** (fixed in that document), **exploratory**
(chosen after the test set was opened, with its specification recorded before it was run and replicated on the 50
training pools) or **descriptive** (no test).

---

## Claim ledger (all checked 2026-12-03)

| Claim in draft | Source |
|---|---|
| ManyIFEval prompt format; 216 tasks; 15 types; official verifiers | `pilots/results_page_v2/METHODS_EXPLAINED.md` §0.5, §1; `pilots/high_k/PRESPEC.md` |
| 72 pools × 3 tasks from different families; 10 exact instructions; witness passes all 10 verifiers per task | METHODS_EXPLAINED §1.1; PRESPEC l.36 |
| Chains A–J, prefixes k ≤ 9, full set k = 10; each instruction in exactly k of 10 subsets | METHODS_EXPLAINED §1.2 |
| k(k−1) COA orders; Williams at k = 6, 10 | METHODS_EXPLAINED §1.2; PRESPEC l.60–63 |
| 2,500 ordered lists per pool (10 + 2,400 + 90) | arithmetic; METHODS_EXPLAINED §0.6 step 6 |
| Test: all 1,023 subsets, 2k Williams orders | METHODS_EXPLAINED §1.2; PRESPEC l.60–65 |
| Matches built from metadata before outcomes | `results/k10_paper/prespec/K10_TEST_PRESPEC.md` §6 |
| Three models; 5 responses; T 0.6, top-p 0.9; 2,048 tokens; Gemma has no defaults | PRESPEC l.71, l.87 |
| Gemma-9B end-of-turn cut, declared | PRESPEC l.148–160; `K10_TEST_PRESPEC_ADDENDUM_gemma9b.md` |
| Truncation < 0.5% of test responses (0.45 / 0.34 / 0.01%); no result changes | story page B017 (tables/trunc_rates_*.csv) — **re-check table before final** |
| 50 / 22 pools, no task in both; 375,000 / 775,500 prompts | METHODS_EXPLAINED §1.3; PRESPEC l.66–68 |
| S block columns | `src/mife/k10paper/recipe_k10.yaml` structure_columns |
| H = final prompt token; five candidate rows incl. pre-final-norm; layer by H1 CV loss, reused | recipe_k10.yaml layer_selection; addendum l.16; `results/k10_paper/v2/cv/*/obj1/selection.json` (selected rows 16 / 27 / 21) |
| 15 ridge-logistic heads on counts; shared S penalty, grids, folds, tie rule | recipe_k10.yaml objective1, common |
| Grouped 5-fold CV over 50 pools; refit frozen before test | K10_TEST_PRESPEC §1 |
| Primary B1→H1, B2→H2; secondary B1→B1+H, B2→B2+H | PAPER_LEDGER scope (2026-12-02 narrowing of the prespec's primary list) |
| NLL primary; AUROC; clipping | K10_TEST_PRESPEC §5 |
| Δ-MSE, noise cancels, weights | K10_TEST_PRESPEC §6; METHODS_EXPLAINED §3.3, §3.10 |
| R²_true formula; control = type × cell × tenths of B2-predicted risk | story page B059 |
| Noise-adjusted RMS incl. between-order correction for position | METHODS_EXPLAINED §3.9; story page B049 |
| Bootstrap 10,000, paired; jackknife-t for types; pointwise + Holm/BH check | K10_TEST_PRESPEC §5; story page B158 |
| Status definitions | PAPER_LEDGER |

## Review notes (newcomer and reviewer passes)

Changes made after the review passes (draft_check, newcomer read, reviewer read):
- Split six sentences of 46–60 words.
- "One per compatible type" was unclear: now "ten mutually compatible instruction types, each with parameters drawn
  from ManyIFEval's released generators".
- "Task families" was used before being defined: now flagged as our own grouping with an appendix pointer.
- Reviewer gap: the contrast table defines adding an instruction as a strict append, but the size in Table 2 (factor sizes) comes
  from the position-balanced subset measure. Added one sentence saying so.
- Truncation footnote checked against `pilots/results_page_v2/tables/trunc_rates_test.csv` (max 0.45% of responses).
- Kept: what predictors share and what they do not (dimension, source, the layer search), written that way from the
  start.

Resolved 2026-12-03 (Nicky):
1. Primary comparisons: only B1 → H1 and B2 → H2 matter. Wording now "The primary comparisons, fixed in the
   pre-specification, are B1 → H1 and B2 → H2", which is accurate and mentions nothing else.
2. Selected layers (16 / 27 / 21) and Gemma-2B's edge selection go to Appendix B (recorded in the outline).
3. Length: example sentence after the contrast table cut (Figure 1 carries it); R²_true formula moved to Appendix C,
   definition kept in words.
4. Hewitt et al. (2021) verified: arXiv 2109.09234, authors Hewitt, Ethayarajh, Liang, Manning; arXiv comments list
   EMNLP 2021; matches `report/neurips_draft/refs.bib` (hewitt2021conditional; page numbers not re-checked). The
   conditional form (probe on baseline + representation vs baseline alone) was confirmed in the full read of the
   paper on 2026-12-02.
5. Empty responses: none on the test pools in any model; 150 zero-token Llama responses on the training pools
   (0.008%), from `pilots/high_k/data/verification/*_{train,test}.parquet` (n_output_tokens). Gemma-9B text after the
   end-of-turn cut was not separately checked. Not mentioned in the draft.
