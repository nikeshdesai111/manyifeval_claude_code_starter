# K10 audit and proposal against the unified task-probe plan (2026-12-03; proposal, nothing here is run or frozen)

Responds to `Unified_Task_Probe_Research_Plan.md` (section 0 asks for an audit and proposal before any code change).
Scope: ManyIFEval K10 only. K10 TEST was opened on 2026-11-27, so every analysis below is exploratory; the working
order stays TRAIN out-of-fold, then freeze and hash, then TEST with TRAIN beside it.

## 1. What exists (checked on disk today)

| Item | State | Where |
|---|---|---|
| Data | 50 TRAIN pools / 150 tasks / 375,000 prompts (2,500 per task); 22 TEST pools / 66 tasks / 775,500 prompts; k = 1..10; 5 responses per prompt; three models on identical prompts | `pilots/high_k/data/inputs/prompts.parquet` |
| Predictors | REF_structure, B1, B2, H1, H2 saved out-of-fold (TRAIN) and TEST | `results/k10_paper/v2/predictions/` |
| Hidden states | Final prompt token, every layer, full prompts only, extracted on Betty (CUDA). No task-only state exists | `pilots/high_k/data/features/` |
| Rule-free responses | 20 per task and model for all 216 tasks, text stored, same decoding as K10 | `pilots/awkwardness/data/generations/` |
| Task endpoint (T0) | Double-centred task x instruction residual within (pool, configuration), configurations with all 3 tasks, equal weight per k, pool bootstrap 10,000 | `PRESPEC_task_decomposition.md` part C; `pilots/awkwardness/code/analysis.py` |
| Composite awkwardness W (T3 with W) | Done, TRAIN and TEST. Overlap share (W added to both sides) 0.16 / 0.25 / 0.16 on TEST, 0.01 / 0.27 / 0.15 on TRAIN | `pilots/awkwardness/RESULTS_overlap.md`, `tables/awk_overlap_*.csv` |
| W reliability | Spearman-Brown 0.94 pooled for Llama; per type in the table | `tables/awk_reliability_train.csv` |
| Cross-model hidden state (T5) | TRAIN refits running now as E3 of `PRESPEC_explain_gain_DRAFT.md` | `results/k10_paper/explain/` |
| Position / count / companions table test | TRAIN refits running now as E1 | same |
| Cross-model agreement of shifts, awkwardness on large cells, title-quotation forms | Done on TRAIN (E2, E4, E5) | `tables/explain_e{2,4,5}_train.csv` |

Not present: L / F / N features, any property-decoding test (T2), task-only representations (T4).

## 2. Assessment of the unified plan for K10

Sound and kept: three-way separation (association, decodability, overlap with the gap); same block added to both
predictors; absolute gap reduction with the four losses as the primary read-out; pool as the unit; W kept as the
reference; T6 deferred.

Problems, with the proposed remedy:

1. **More feature blocks will not sharpen an answer that is limited by precision.** The existing W overlap for Llama
   is 0.01 on TRAIN and 0.16 on TEST, with intervals 20-50 points wide. Splitting W into three blocks gives three
   noisier shares. Remedy: the primary read-out per block is (a) what the block explains of the interaction by itself
   and (b) what it adds to B2c and to H2c, as absolute MSE changes. The overlap share is reported only where the
   reference gap is stable.
2. **No ceiling is defined.** W, L, F, N and a task-only state are all constant across lists for a (task,
   instruction) pair. They can only explain the part of the interaction that is the same in every list. Nobody has
   measured how large that part is, or how much of the probe's edge sits in it. Without it, "16-25%" cannot be read.
   Remedy: new test T0b below. It needs saved tables only and should run first.
3. **L / N is partly an exact identity, not a new measurement.** For the count instructions W is
   log(threshold) - log(count), and log(count) = log(exposure) + log(rate). So L and N for those types are an exact
   split of the existing W. This makes the decomposition clean and cheap, and it should be stated as such.
4. **L / F / N cannot reach the two types where the gap is largest.** Quotation and title carry a large part of the
   edge (quotation gap 3.5 / 5.1 / 4.5 x10^-3 on TEST) and W has zero overlap there, because rule-free responses
   almost never contain a title in `<<>>` or outer quotation marks. E5 shows what happens instead: the model puts
   the quotation marks on a first line or a title. Remedy: one predeclared F feature aimed at this, "the natural
   response opens with a heading or title-like line", plus the general list / markdown share. If it does not work,
   these two types are reported as unexplained by natural-response properties.
5. **T4 as written is underpowered and expensive on K10.** A task-only state is one vector per task: 150 TRAIN
   tasks, about 100 per instruction type (each pool holds 10 of the 15 types), against 2,304-4,096 dimensions.
   Refitting the full heads with a task-only block costs about an hour per model per fit and mostly measures
   shrinkage. Remedy: run T4 at the (task, instruction) cell level as a stacked comparison on the T0 residuals with
   the representation reduced to a small number of TRAIN-fold principal components, identical for the task-only text
   embedding and the task-only hidden state. T0b gives the ceiling for it.
6. **T4 and T2 need a new extraction.** 216 task-only prompts x 3 models, under 110 tokens each, weights and
   BGE-M3 are local: minutes on the Mac. But the standing rule is "do not re-extract anything", and the full-prompt
   states came from Betty (CUDA), so a Mac extraction is a different backend. The task-only state would be its own
   block and never mixed into the full-prompt block. Needs owner approval.
7. **Nested cross-fitting.** The plan is right that stacking on global out-of-fold base predictions leaks slightly.
   Refitting every base model inside every outer fold is 5x the K10 fitting cost and not feasible by 7 December.
   Remedy: keep the current TRAIN procedure, state the limitation, and treat TEST (base models fitted on all TRAIN,
   stack coefficients from TRAIN) as the leak-free estimate. TRAIN and TEST already agree for W.
8. **Stack size.** Type-specific coefficients for several features on about 40 fitting pools overfit quickly.
   Remedy: at most 1 L, 1 N and 3 F features per type, ridge with one fixed penalty set before fitting, no search.
9. **Noise.** Paired MSE differences between two predictors on the same outcomes do not need a noise correction, so
   they are primary. The covariance-aware correction matters only for "share of explainable variance" statements;
   run it once as a sensitivity on the T0 endpoint (response-level labels are stored), not everywhere.

## 3. Proposed K10 tests (ordered; IDs follow the unified plan)

**T0b. How much of the task effect is list-independent (new; saved tables; run first).**
Split the double-centred residual of each (task, instruction, configuration) cell into its mean over configurations
(list-independent part) and the remainder (list-specific part); do the same for B2 and H2 predictions.
Report per model: noise-corrected share of the observed interaction that is list-independent; the probe's edge
MSE(B2c) - MSE(H2c) on each part.
Reading: edge mostly in the list-independent part means task-level properties can in principle explain it and the
low W share is a real negative for W. Edge mostly in the list-specific part means no task-level property can explain
it, and the takeaway becomes "the probe reads how this task interacts with this particular list".

**T1. Feature blocks from the stored rule-free responses (no generation).**
- L: mean log(1 + words) per task and model.
- N, per type, as the checker counts: number_sentences sentences per word; keyword frequency and letter frequency
  rate per word / per character; capital-word frequency rate per word; no-comma commas per word; paragraphs blocks
  per word; bullets bullet lines per line; placeholders presence; keyword existence fraction missing; forbidden
  words fraction present; all-capitals / all-lowercase letter share (already a rate). number_words has no N (its
  quantity is L). Title and quotation: unsupported for N.
- F (same for every type, at most 3): opens with a heading or title-like line; share of lines that are list items or
  markdown; mean sentence length (dropped for number_sentences, where it is N).
- Gate: split-half (10 / 10) Spearman-Brown reliability of the double-centred feature >= 0.70 per model and block,
  on TRAIN, before any outcome is joined. Failures are listed, not dropped silently.
Outputs: `task_feature_dictionary.csv`, `task_feature_reliability.csv`.

**T3. Overlap with the gap (stack on T0 residuals; existing awkwardness machinery).**
Blocks: L, N, L+N, F, L+F+N, W (existing, unchanged). Each block enters as feature x type, added to B2c and to H2c.
Reported per block and model: the four losses; block alone; gain to B2c; gain to H2c; absolute gap reduction; share
only where the reference gap's interval excludes zero. Full-support and common-support (types where N exists).
Also per type, so quotation and title are visible.

**T2. Does the hidden state anticipate these properties better than the text (needs the task-only extraction).**
Unit: task (150 TRAIN, pool-grouped folds). Predict L, each F, and each N (per type) from the task-only BGE-M3
embedding and from the task-only hidden state, both reduced to the same number of TRAIN-fold principal components,
same ridge. Report held-out R^2 and the paired difference, overall and for within-pool task differences.
A no-extraction fallback exists: the mean full-prompt state per task from the cached features; it answers a slightly
different question and would be labelled so.

**T4. Task alone or full context (cell-level, needs the same extraction).**
On T0 residuals: B2c; B2c + P_T; B2c + H_T; H2c; H2c + H_T, where P_T and H_T enter as (k principal components) x
type with a fixed ridge. Layer for H_T: the model's already-selected H2 layer, no search. Report absolute gains;
"recovered share" of the full-state edge only against the T0b ceiling.

**T5. Own or another model's state.** Already running as E3; report the 3 x 3 matrix on the task endpoint as well
as the other factors.

**Kept from the current draft spec, outside the unified plan (position, count, companions):** E1 table test, E2
cross-model agreement, E5 named case. These answer the professor's "where does the gain come from" for the three
factors the unified plan does not deepen.

Dropped or deferred on K10: T6; full-head refits with a task-only block; nested base refits; D (no step
manipulation in K10).

## 4. Cost and order

| Step | Needs | Rough cost |
|---|---|---|
| T0b | saved tables | under an hour including checks |
| T1 features + reliability | stored rule-free responses | half a day (per-type checker audit is the work) |
| T3 | T1 | an hour of compute; reuses `analysis.py` |
| Task-only extraction (3 models + BGE-M3) | owner approval | minutes of compute, one MPS job at a time, after the current refits |
| T2, T4 | extraction | half a day |
| E1 / E3 analysis | refits now running (Gemma-2B table fits done; swapped-state fits and two more models to go) | finishes overnight at the current rate |
| Freeze, TEST, write-up | owner approval | one day |

Target: T0b, T1, T3 on TRAIN by 4 December; T2 / T4 and E1 / E3 by 5 December; freeze and TEST on 5-6 December.

## 5. Owner decisions needed

1. Approve T0b as the first step and as the ceiling against which every task-level share is read.
2. Approve the task-only extraction on the Mac (new extraction, different backend from the Betty full-prompt states,
   kept as a separate block). Without it, T2 runs in its fallback form and T4 is dropped.
3. Approve the T1 dictionary above (one L, one N per type, three F), with title and quotation marked unsupported
   for N.
4. Accept no nested base refits on TRAIN, with TEST as the leak-free estimate.
5. One spec or two: fold these into `PRESPEC_explain_gain` (one freeze, one TEST run) or keep a separate
   `task_explanation_prespec`. Recommendation: one spec, with the unified plan's IDs as section labels.
