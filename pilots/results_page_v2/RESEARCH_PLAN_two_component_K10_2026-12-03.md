# K10 research plan, two-component organisation (2026-12-03; proposal for owner approval)

Updates `task_explanation_audit_K10.md` and the K10 side of `Unified_Task_Probe_Research_Plan.md` after the ceiling
test. Nothing in the list-specific section has been run. K10 TEST was opened on 2026-11-27, so every analysis here is
exploratory; order of work stays TRAIN out-of-fold, then one frozen and hashed spec, then TEST with TRAIN beside it.
All numbers below are K10 TRAIN, Llama / Gemma-2B / Gemma-9B, from the tables named.

## 0. Organisation

1. **RQ1** Do hidden states predict individual-instruction violations better than text? (existing; unchanged)
2. **RQ2** Where: position, append / count, companions, task. (existing four controlled analyses; unchanged)
3. **RQ3** Why, for task. The task x instruction effect is split into two parts and each gets its own question:
   - **A. List-independent:** the part of "this task hurts this instruction" that is the same in every list.
   - **B. List-specific:** the part that changes with the surrounding instructions.
   - **Supporting:** what the representation contains (decoding, task-only state, another model's state).

The same frame applies to the difficulty dataset with "step level" in place of "task" (section 6).

## 1. What the split is, and three cautions about the diagram's percentages

`tables/explain_t0b_train.csv`. Of the real (noise-free) task x instruction effect, 55 / 55 / 62% is list-independent.
Of the probe's edge over text, 50 / 68 / 66% is list-independent and 50 / 32 / 34% list-specific.

1. The edge shares have wide intervals (list-independent share 0.30-0.63 / 0.40-0.82 / 0.49-0.81). "About half to
   two-thirds" is the honest wording, not a point value.
2. The split depends on the definition. If "the same in every list" is relaxed to "the same in every list of the same
   length", the list-independent share of the effect rises to 65 / 67 / 71%. So about ten points of the effect is
   task x instruction x count, which a task property scaled by list length could reach.
3. Therefore the list-independent share is a ceiling only for predictors that use a task property and nothing else. A
   task property combined with context features (length, slot, which companions) is not bound by it. B4 tests this.

## 2. Component A: list-independent (mostly done on TRAIN)

Each candidate is judged on three things: does it predict the effect alone, does it help each predictor, and how much
of the probe's edge disappears when both predictors get it (`tables/explain_t3_train.csv`). Edge = 2.70 / 2.30 / 3.15
(x10^-3 MSE); its list-independent part = 1.34 / 1.57 / 2.08.

| Candidate | Status | Finding |
|---|---|---|
| Reasoning complexity | Not testable on K10 (no manipulation) | Difficulty dataset only |
| Response length | Done | Explains nothing alone (0.00 / 0.59 / 0.05, all intervals include 0); edge share 0.03 / 0.10 / 0.05 |
| Response organisation | Done | Nothing alone; slightly harms both predictors on the Gemmas; does not reach title or quotation |
| Natural propensity | Done | Carries what awkwardness carried: alone 0.95 / 2.72 / 2.05; edge share 0.07 / 0.37 / 0.26 (Llama's interval includes 0) |
| Original awkwardness (reference) | Done | Alone 0.86 / 3.04 / 2.32; edge share 0.08 / 0.34 / 0.22 |
| Ceiling context | Done | Probe captures about 21% of the list-independent effect, text 4-7%, awkwardness 5 / 20 / 14%, probe + awkwardness 25-29% |

Reading so far: awkwardness is natural propensity; length and organisation are not explanations; propensity accounts
for a real part of the edge on the two Gemmas and little on Llama; quotation, title and bullets hold large edges that
no natural-response property reaches; about 70% of the list-independent effect is predicted by nothing we have.

Remaining for A (small):
- A1. Put the propensity overlap directly on the list-independent endpoint (cell means), so the share is read against
  the right denominator with its own interval. Saved tables; under an hour.
- A2. The sentence-count oddity (probe worse than text for Llama and Gemma-2B). One diagnostic table.
- A3. TEST replication after the freeze.

## 3. Supporting representation analyses

| Analysis | Status | Finding |
|---|---|---|
| Decoding: does the task-only hidden state anticipate the natural answer better than the task-only text embedding? | Gemma-2B done; Llama and Gemma-9B extracting | Held-out R2, text -> hidden: length 0.20 -> 0.39, heading 0.49 -> 0.77, list share 0.58 -> 0.70, sentence length 0.22 -> 0.52, propensity 0.06 -> 0.18; all differences above 0 (`explain_t2_train.csv`) |
| Task-only vs full prompt | Gemma-2B done | Task-only state alone 2.16 vs task-only text 0.15 at 10 components, but no difference at 5 and both overfit at 20. 150 tasks cannot support a headline; supporting evidence only (`explain_t4_train.csv`) |
| Another model's hidden state | Refits running (Gemma-2B done, two models to go) | Analysis pending |

A tension worth stating in the paper: the hidden state decodes length and organisation well, yet those properties do
not explain the edge. Decodable is not the same as responsible.

## 4. Component B: list-specific (proposed; nothing run)

### What it asks, in plain terms
The companion analysis asks: when the title instruction replaces another one, does quotation fail more? Component B
asks: does that same replacement hurt quotation more for a poem than for an email, and does the probe see that
difference coming better than the text does? The same for moving the target to another slot, for adding an
instruction, and for reordering the others.

### Why the existing data supports it
Every list is used with all three tasks of its pool. So every matched contrast already built exists three times, once
per task, with nothing else changed. Checked today on the match tables: position 457,500 triplets, companion swaps
188,000, append 37,000; every one has all three tasks. Subtracting the triplet mean from a contrast leaves exactly
"how the effect of this context change differs by task".

### B1. Four controlled interaction analyses (reuses the encompassing engine as it is)
For factor F in {position, append, companions}: take the existing matched contrasts, the observed shift y, its noise
variance V and the predicted shifts, and add one control: fixed effects for the triplet (same pool, same pair of
lists, same target, three tasks). The engine already demeans within cells, corrects for noise and re-estimates the
fixed effects in every bootstrap replicate. Per factor and model this gives the three things asked for:
1. **Is the interaction real?** Noise-free variance of the within-triplet shift, with its interval, and as a share of
   the factor's total shift variance. Gate: interval above zero.
2. **Does the probe predict it better?** Within-triplet R2_true for REF_structure, B2 and H2, and the paired
   Delta-MSE (B2 minus H2).
3. **Does it matter for the list-specific edge?** Not answerable here: matched contrasts are differences of two
   lists and use a subset of lists, so their MSE is on a different scale from the T0b edge. B2 answers it.
- **Arrangement:** same instruction set, same target slot, companions reordered. The lists come in paired orderings
  (o00 / o01), but coverage with the target slot held fixed has to be counted first; if it is thin, arrangement is
  covered only by B2's "before / after the target" terms and reported as such.
- Sensitivity: the same with the risk-decile control, because a pure change in overall risk produces interactions on
  the probability scale that are not interactions on the logit scale.

### B2. One joint decomposition of the list-specific part (new; saved tables only)
The four interactions overlap (slot and length are tied; a companion's effect depends on whether it is before or
after), so their separate R2 values must not be added. A defensible joint statement:

For each (task, exact instruction) cell there are about 1,800 lists. Describe a list, from the target's point of view,
by nested feature families: (1) list length; (2) target slot given length; (3) which companions are present; (4) which
companions are before the target; (5) everything else. Within each cell, fit the list-specific residual on these
families by ridge least squares.
- **Real variation per family:** fit on a random half of the lists, score against the other half. Sampling noise is
  independent across lists, so the cross-half covariance is a noise-free estimate of the variance each family carries.
- **Probe vs text per family:** project B2's and H2's predicted residuals on the same nested spaces (predictions carry
  no sampling noise) and score each truncated prediction against the observed residual.
- **Share of the list-specific edge:** the edge of the truncated predictors, level by level, sums exactly to the total
  edge (the same identity as in T0b). The split depends on the order in which families enter, so report the average
  over all orders of families 1-4 (Shapley) with the minimum and maximum over orders beside it, and family 5 as the
  remainder. Wording: "attributed under this decomposition", never "caused by".
Weights, per-k averaging and the pool bootstrap as in T0b. Cost: an afternoon to write and check on synthetic data
with known components; minutes to run; CPU only.

### B3. Remaining higher-order interactions
Family 5 of B2: the part of the list-specific effect and of the edge not carried by length, slot, companion identity
or order. Reported as a remainder with its interval. No separate three-way significance grid.

### B4. Can task properties plus context reach the list-specific part?
Two low-parameter models, fitted across pools (5 folds), scored on the list-specific residual:
1. **Scaling:** list-specific residual = list-independent pattern of the cell x a function of (length, slot). Tests
   whether the "interaction with the list" is mostly the same task x instruction pattern getting stronger in long
   lists or late slots. The cell pattern comes from the other half of the lists, so noise does not leak.
2. **Property x context:** natural propensity of the target, and of each companion for this task, x (length, slot,
   before / after), one coefficient set per instruction type. Tests, for example, whether a task that naturally
   produces a title-like first line makes the title companion more damaging to quotation.
If either captures a real share, section 1's ceiling is restated accordingly, and the "list-specific" box is partly
explained by task properties after all.

### Power
The list-specific effect is 7.8 / 10.2 / 7.2 (x10^-3) and the list-specific edge 1.36 / 0.74 / 1.07 with intervals
excluding zero. Splitting an edge of that size four ways will give wide intervals per family, especially for
Gemma-2B. Expectation to set now: B1 (is it real, who predicts it) should be clear; B2's shares may only support
"mostly X" or "spread across families".

## 5. Priority to 7 December

| When | Work | Needs |
|---|---|---|
| 3 Dec night (running) | Task-only extraction for Llama and Gemma-9B; remaining refits | nothing new |
| 4 Dec | B1 on TRAIN; B2 written, synthetic check, TRAIN; A1, A2; decoding and task-only tests for all models | owner go-ahead for B |
| 5 Dec morning | B4 on TRAIN; ladder / other-model analysis when refits finish; arrangement coverage decision | - |
| 5 Dec afternoon | One spec for everything (existing draft + A + B), owner approval, freeze, hash | owner approval |
| 5-6 Dec | TEST run once: B2 / H2 TEST predictions exist; new-block refits on all TRAIN for TEST | compute overnight |
| 6-7 Dec | Tables, one-page summary, proposed paper text | owner review |

Cut first if time runs short: B4 model 2, arrangement as a separate B1 analysis, the other-model refits for Llama and
Gemma-9B, T4 beyond a supporting sentence. Not cut: B1, B2, A1, TEST replication of what is claimed.

## 6. Difficulty dataset (for the other worktree; nothing here touches its sealed TEST)

- Same frame, with the three step versions of a scenario in place of three tasks. Lists are shared across step
  versions, so the triplet construction of B1 and the decomposition of T0b / B2 transfer without change.
- It is the only place "reasoning complexity" can be tested. It cannot stand in for broad task variation: its three
  versions share scenario and answer by design.
- Run T0b there first. The mean step effect is weak (D2), so the step x instruction effect, and above all its
  list-specific part, may be too small to analyse. If the noise-free list-specific variance has an interval including
  zero, component B is reported there as not measurable, not as negative.
- Shared outputs keep the unified plan's file names and experiment IDs; this plan adds T0b and B1-B4.

## 7. Decisions for the owner

1. Go-ahead to run B1, B2, B4 and A1-A2 on TRAIN (CPU, saved tables only).
2. Feature families and their order-averaging in B2, fixed before running.
3. One frozen spec covering the earlier draft plus A and B, with a single TEST run.
4. The cut order in section 5.

## 8. Extension G1-G6: the remaining list-independent advantage (added 2026-12-03 evening; proposal, nothing fitted)

Owner approved the direction in principle. Only the G6 support check below has been run (TRAIN, descriptive, no
predictor read): `explain_g6_support.py` -> `tables/explain_g6_support_train.csv`.

### Ledger (each part of the task x instruction effect is owned by exactly one box)
1. **Persistent:** the same at every instruction count. Candidates: natural propensity (done), its distribution (G3),
   single-instruction compliance beyond propensity (G2).
2. **Load-dependent (G6):** changes with the instruction count only, whichever instructions are in the list. This is
   the task x instruction x count term. It leaves component B: B's families start at "target slot given length".
3. **List-specific (B):** changes with the list at a fixed count.
Section 1's two definitions (55 / 55 / 62% and 65 / 67 / 71%) are the boundaries of box 2.

### G1 Locate (primary)
Per model and type, on the cross-half list-independent endpoint: edge, edge after propensity, after L + F + N, remainder,
pool-bootstrap intervals. About 33 instructions per type, so pre-declared type groups are reported beside single types.
Types with no defined propensity (number_words, title, quotation) are labelled "not defined", not "uninformative".

### G2 Single-instruction compliance (primary; behavioural reference, not a mechanism)
Features from the k = 1 responses (5 per cell): continuous checker distance and shrunken violation rate, transformations
fixed on TRAIN. Evaluation on k >= 2 only, edge and decomposition recomputed on that support. Blocks enter in the order
propensity, then single-instruction compliance; the reverse order is reported too. The overlap as measured is the
primary number. A reliability-corrected value is a sensitivity analysis only: the correction assumes classical,
task-independent noise, which a 5-response binomial rate near 0 does not satisfy.

### G6 Susceptibility to instruction load (primary)
Support check (cell effect double-centred within pool and count; noise-free variance x10^-3, Llama / Gemma-2B / Gemma-9B):
- Size of the task effect by count: k=1 24.2 / 30.9 / 15.8; k=5 12.5 / 19.0 / 15.2; k=10 17.3 / 18.8 / 21.4. Overall
  it is not smaller with one instruction.
- But the pattern changes: correlation of the single-instruction pattern with the pattern at k = 2 is 0.84 / 0.80 /
  0.87, at k = 5 0.62 / 0.49 / 0.59, at k = 10 0.37 / 0.33 / 0.36. Cross-count covariances use different prompts, so
  they need no noise correction; only the k = 1 variance in the denominator relies on the 2 / 3 response split.
- By type (k=1 -> k=5-10): rises for number_words (3.4 -> 14.8 / 15.5 -> 28.9 / 22.5 -> 35.4), quotation on Llama and
  Gemma-9B (6.8 -> 10.5, 4.2 -> 8.5), title on Llama only (3.8 -> 9.3), placeholders on Gemma-9B (8.3 -> 54.5); falls
  for paragraphs, bullets and the case instructions. Quotation's k=5-10 pattern is unrelated to its k=1 pattern on Llama
  (-0.01) and Gemma-2B (0.11). Per-type intervals are in the table and are wide at k = 1.
Data support: yes. Every cell has 5 / 20 / 90 responses at k = 1 / 2 / 3 and more above.

Analyses:
- G6a Describe: the 10 x 10 noise-free cross-count covariance of cell effects, per model and type; persistent share =
  squared correlation with the low-count pattern.
- G6b Probe vs text on emergence: target = cell effect at k minus cell effect at k = 1 (noise in k = 1 adds variance
  to the target but no bias); score the same contrast of B2's and H2's predicted cell means; noise-corrected MSE and
  R2_true as in the encompassing engine.
- G6c Share of the remaining edge: list-independent-given-count edge at k >= 2 with both predictors given, in order,
  propensity, single-instruction block, single-instruction block x count. What is left after the third step is the
  load-dependent edge not reachable from single-instruction behaviour.
Caution: on the probability scale a rising base rate creates variance where a floor hid it (title fails 0.4% alone on
Llama). "Emerges" is therefore worded as "becomes visible"; the risk-decile control is the sensitivity analysis.

### G3 Distributional propensity (secondary)
Adds natural satisfaction probability and spread of the checker count only; reliability gate 0.70.

### G4 replaced by a failure-mode audit (secondary)
Fixed text rules classify how TRAIN failures occur for bullets, quotation and title; then a matching natural-response
property is tested as a predictor of that mode.

### G5 Task-only state beyond known properties (secondary, supporting)
Components fixed at {5, 10, 20}, all reported, same rule for text and hidden.

### Order of work
G1, G6a, G2, G6b-c, B1; then B2 (with the ledger above), the audit, G3; G5 last.

### Difficulty dataset
G1, G3 and G6 transfer with step version in place of task if the count range and rule-free responses are there; G2 needs
single-instruction prompts. Gate each on within-scenario reliability. Its TEST stays sealed.
