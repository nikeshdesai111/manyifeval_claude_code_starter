# Plan: positive explanations for the probe's advantage on position, appending and companions

Status: PROPOSAL for review (2026-12-04). Nothing here has been implemented except a design-only coverage audit
(`pilots/results_page_v2/explain_ref_coverage.py`, tables `explain_ref_coverage_{train,test}.csv`; reads prompts
and match tables, no outcomes). No new experiment, held-out run or generation is started by this document.

Model order everywhere: Llama-3.1-8B / Gemma-2-2B / Gemma-2-9B. "Text" and "probe" mean the table-augmented pair
(B2+T, H2+T) unless stated. R2 = share of the noise-free shift explained within instruction type
(`explain_e1_{train,test}.csv`, control `type`).

## 1. What is already established (verified against saved tables)

| Factor | Behaviour | Probe vs text | Structure table | Remaining after the table (held-out R2 gap) |
|---|---|---|---|---|
| Position | Last slot riskiest (C2.2); effect remains when only the target moves (`matched_position`); arrangement of the others matters with the slot fixed (C2.6) | Probe ahead, survives type and risk controls (C2.5); probe predicts the task-dependent part (C3.10, P4) | Closes 0.21 / 0.63 / 0.61 of the gap; 0.04 on Llama when only the target moves (C2.8) | 0.100 / 0.063 / 0.053 |
| Appending | Each added instruction raises risk of those present (C2.3); shape test, last-slot shift, subset append exist | Probe ahead, smallest gain; task-dependent part predicted on Llama only (C3.10) | Closes 0.32 / 0.58 / 0.80 | 0.064 / 0.020 / 0.022 |
| Companions | Swapping a companion moves risk; effects are 92 / 91 / 83% additive in (target type, companion type) terms on held-out pools (`companion_additive_additivity_test.csv`); pair list with BH; strong vs weak cuts | Probe ahead; slightly worse on weak pairs; task-dependent part on Llama only | Closes 0.18 / 0.56 / 0.52 | 0.052 / 0.031 / 0.041 |

Four facts that shape the plan:

1. **The table already contains type-level behavioural knowledge.** Its heads are per target type and include, for
   each companion type, whether it sits before or after the target. Fitted on training outcomes, that block *is* a
   learned table of directed, order-aware pairwise effects at the instruction-type level. Type-level "pairwise
   interference" and "order sensitivity" are therefore not new information relative to B2+T and H2+T.
2. **A type-level table with no text and no hidden state does almost as well as text + table on position for the
   Gemma models** (held-out R2: T 0.185 / 0.203 vs B2+T 0.197 / 0.212). The text embedding adds little there.
3. **Both predictors miss most of the real shift.** With the table the probe explains 0.24-0.27 (position),
   0.33-0.36 (appending) and 0.22-0.35 (companions) of the noise-free shift on held-out pools. The unexplained
   behaviour is several times larger than the probe-text gap.
4. **Another model's hidden state recovers most of the probe's edge** on training pools (Llama position: own state
   0.275, Gemma states 0.229 / 0.213, text 0.129; `explain_e1_train.csv`, registered pair). Much of what the probe
   adds over text is available to any LLM reading the prompt, which limits how much a *model-specific* behavioural
   reference can account for.

## 2. Assessment of each proposal

| Proposal | Verdict | Reason |
|---|---|---|
| P1 structural blocks | Keep, simplified, cheap | Partly done (REF -> T rung). Ordinal and boundary cannot be separated cleanly: slot indicators by k span first/last. Use three nested blocks: placement (slot indicators, with first/last as a nested sub-block), neighbours, ordering context. Report nested increments, not standalone shares. |
| P2 token distance | Fold into P1 as one block; low prior | Token offsets and rule spans are stored per model. Within a fixed slot, token distance varies only through the lengths of the other instructions, i.e. through companion identity; the structure block already carries lengths. Test at the structure-only level first; stop if it adds nothing. |
| P3 pairwise order sensitivity | Keep as part of one pairwise table | At k = 2 reversing the order is identical to first vs last. Separable only by decomposing into a target term (general last-vs-first) and a pair residual. |
| C1 pairwise interference | Keep; the core new experiment | Must be exact-instruction level to be new (type level is in the table). Raw k = 2 minus k = 1 mixes load, position and pair effects; use companion contrasts at the same count. |
| C2 general vs pair-specific | Keep as the decomposition of the same table | Target vulnerability cancels in a matched swap (as you note); only companion disruptiveness and the pair residual can explain swaps. Target vulnerability is the relevant term for appending. |
| C3 transfer simple -> complex | Keep, as the by-count readout of the same test | "Higher-order interference" is not claimable from this design; report "departure from the pairwise reference". |
| A1 load sensitivity | Merge | It is the target marginal of the pairwise table (mean effect on A of adding any second instruction). Type-level load slopes are already in the heads. |
| A2 appended instruction's disruptiveness | Merge | Companion marginal plus pair residual of the same table. |
| A3 existing interference | Defer | Only if the pairwise reference is informative; one pre-declared summary (sum of pairwise terms involving the target). |
| Question C (decode the property from text vs state) | No new experiment | The evaluation restricted to the 1 -> 2 transition and to k = 2 already measures whether the probe predicts two-instruction effects better than text (`eval2_append_by_transition`, position and companion strata by k). Read from saved tables. |

**Is the pairwise behavioural reference more promising than decomposing the table?** Yes for scientific content,
with two cautions. (a) At the type level it should close almost nothing, because both predictors already have it;
that is still worth showing once, since it is what makes "the table is partly behavioural knowledge" concrete.
(b) At the exact-instruction level it is new, but the training design cannot support it for companions.

### The coverage problem (design-only audit, saved)

| | Training pools | Held-out pools |
|---|---|---|
| Two-instruction lists per pool (unordered pairs of 45) | 10 | 45 |
| Within-list pairs in longer lists that also exist as an in-pool two-instruction list | 0.29 | 1.00 |
| Companion swaps (k >= 3) with both exact-pair references | 0.00 | 1.00 |
| Appended-instruction targets with an exact-pair reference | 0.25 | 1.00 |
| Ordered type pairs seen at k = 2 in at least 6 pools (of 210) | 58 | 154 |

Consequence: exact-pair references can be developed on training pools for appending (a quarter of contrasts) and
partly for position, not for companion swaps. A full exact-pair analysis exists only on the held-out pools, which
have been examined. It would have to be specified blind from the training-pool pipeline, run once, and labelled
exploratory. This is the main decision for you (section 6).

## 3. One behavioural-reference table for all three factors

For target instruction A and companion B, from responses disjoint from every scored contrast (k = 1 and k = 2
lists only; scored contrasts restricted to lists of three or more):

- a(A): violation rate of A alone.
- r(A | B before), r(A | B after): violation rate of A in the two-instruction list with B before or after it.
- Interference I(A,B) = mean of the two orders - a(A). Order sensitivity O(A,B) = r(A | B before) - r(A | B after).
- Decomposition (probability scale; log-odds as a sensitivity at type level only):
  I(A,B) = mu + v_A + d_B + g_AB (load, target vulnerability, companion disruptiveness, pair residual);
  O(A,B) = pi_A + w_AB (general last-vs-first of the target, pair-specific order residual).

Two levels: **type level** (A, B are instruction types; estimated from other pools, cross-fitted by pool, so it is a
population quantity) and **exact level** (the pool's own instructions, pooled over its three tasks: 15 responses per
ordered pair; generation-assisted). No task-specific level: five responses per cell is too few.

Reference-predicted shift for each controlled contrast (the registered estimands, unchanged):

| Contrast | Reference prediction |
|---|---|
| Companion swap, B replaced by C, target A fixed | I(A,C) - I(A,B), using the order matching the swap; v_A cancels |
| Append D to a list containing A | v_A (load on A) + d_D + g_AD, D after A |
| Move A from slot i to slot j | sum over companions crossed of O(A,B) (pair part w_AB; target part pi_A enters only when A enters or leaves the last slot) |

## 4. Experiments, in order

Common rules. Training pools only until a specification is hashed. References from k <= 2, scored contrasts from
k >= 3 (a restricted support, stated as such; the full-support registered results are not replaced). Type-level
quantities, shrinkage constants, reliability gates (0.70, Spearman-Brown on the 2- vs 3-response halves) and
clipping from training pools, cross-fitted by pool. Noise-corrected R2 and squared error as in the encompassing
engine; pool bootstrap that re-estimates cross-fitted references per draw where feasible, otherwise stated as
conditional on the references. Absolute gaps beside ratios. Pointwise by factor and model; three factors x three
models = 9 primary cells per experiment, Holm within model across the three factors. CPU only; no head refits
except E1's text-side refits. No new generation.

### E0. Reliability audit of the references (gate) - priority 1, about 1 hour

1. Question: can a(A), I, O and their components be estimated reliably at type and exact level?
2. Estimand: split-half reliability (2 vs 3 responses, Spearman-Brown) of each quantity, within type; number of
   pools per type pair; variance of g_AB and w_AB after removing sampling noise.
3. Data: training k = 1 and k = 2 responses (50 pools x 10 instructions x 3 tasks x 5; 20 ordered lists per pool).
4. Outcomes and stopping: a component with reliability below 0.70, or noise-free variance not distinguishable from
   zero, is dropped before any outcome is examined, and listed as "not estimable", not "uninformative".
   Expected: marginals (v_A, d_B, pi_A) reliable; exact-pair residuals marginal; type-pair residuals for the 58
   well-covered pairs only.
5. Establishes what can be tested. Does not look at k >= 3 outcomes.

### E1. Which structural information closes the gap? - priority 2, about 1-2 hours

1. Question: is the table's closure due to where the target sits, to its neighbours, or to the order of companions?
2. Blocks (nested): placement (slot indicators by k; first/last as a sub-block) -> + neighbours (adjacent types,
   last-slot type) -> + ordering context (each companion type before/after) -> + token distance from the target's
   span to the end of the prompt and to the task (new).
3. Procedure: structure-only heads for every rung (seconds each); text + block refits (minutes each). Probe refits
   are not needed: the probe's own gain from the whole table is known and small (held-out position 0.007 / 0.038 /
   0.027), so each block's contribution to closure is bounded by the text baseline's gain from it.
4. Readout: nested increments in R2 for structure-only and text rungs, per factor and model, out of fold.
5. Interpretation: increments are order-dependent; reported in this one fixed order, with first/last and token
   distance also reported "last in".
6. Stopping: token distance is dropped unless it adds to the structure-only rung beyond the other blocks with an
   interval above zero in at least two models.
7. Establishes which structural facts matter. It is about accessibility of information as much as its presence
   (first/last is derivable from slot and count).

### E2. Does two-instruction behaviour transfer to longer lists? - priority 1, about 2 hours

1. Question (your Question A): how much of the real shift under a controlled change in lists of three or more is
   predicted by the reference built from one- and two-instruction behaviour, with no predictor involved?
2. Estimand: noise-free R2 of the observed shift on the reference-predicted shift (cross-fitted slope per type),
   per factor, model and count k; components entered nested: marginals, then pair residuals.
3. Levels: type level for all three factors; exact level for appending (the 25% of contrasts with a reference)
   and for position pairs whose crossed companions are all covered.
4. By count: the same R2 at k = 3 ... 10 (transfer curve), as for the task pattern (C3.8).
5. Outcomes: (i) transfers and stays flat with k: stable pairwise relationships; (ii) transfers and decays: effects
   become context-dependent; (iii) does not transfer: stop the behavioural line for that factor.
6. Stopping: if neither level reaches a noise-free R2 with an interval above zero for a factor, no gap-closure
   experiment is run for it.
7. Does not establish higher-order interaction; the remainder is "departure from the pairwise reference", which
   includes noise in the reference, probability-scale nonlinearity and genuine context dependence.

### E3. Does the reference account for the probe's remaining advantage? - priority 1, about 2 hours, depends on E2

1. Question (your Question B): when both table-augmented predictors are given the reference-predicted shift, how
   much of the remaining gap closes, and who gains?
2. Procedure: second stage in the encompassing engine: shift ~ predictor's predicted shift + reference-predicted
   shift, slopes cross-fitted by pool; no head refits. G0 = error(B2+T) - error(H2+T); GX with the reference added
   to both; closure, remaining absolute gap, each predictor's own gain. Registered pair beside it.
3. Rows: type-level marginals; type-level pair residuals; exact-level (appending, covered position pairs).
4. Expected and its reading: type-level rows close little (both predictors already hold type-level pair knowledge
   through the table). If exact-level rows close a meaningful part with the text gaining more than the probe, the
   statement is: the probe anticipates instruction-specific consequences that the table's type-level knowledge does
   not carry. If nothing closes while E2 shows the reference is informative, the probe's edge is not this
   information, and the reference identifies predictable behaviour that neither predictor captures.
5. Stopping: no further feature variants after these rows.

### E4. Two-instruction effects themselves (your Question C) - priority 3, minutes

Read from saved registered tables: probe vs text on the 1 -> 2 append transition and on k = 2 position and
companion strata, both pairs. No new computation beyond tabulation.

### E5. Held-out exact-level analysis (needs your decision) - one run, scoring only

Companion swaps have no exact-pair coverage on training pools; held-out pools have full coverage for all three
factors. If E2-E3 on training pools justify it, freeze the pipeline (features, gates, rows, reading rules) in a
hashed specification, run once, label exploratory. Coefficients (second-stage slopes, type-level tables) come from
training pools; exact-level references necessarily come from each held-out pool's own k <= 2 responses, which is
the same generation-assisted status as single-instruction compliance.

### Deferred or dropped

- A3 (existing interference): only if E2 shows transfer; one summary, declared in the E5 specification.
- Task-specific references: five responses per cell; not estimable.
- New generation (more two-instruction lists on training pools): would give training coverage for companions
  (35 further pairs x 2 orders x 3 tasks x 5 responses per pool and model). Not recommended before E2-E3.
- Further probe refits per structural block: only if the text-side bound in E1 is too loose to interpret.

## 5. What each outcome would let the paper say

| Factor | What moves risk | Where the probe is ahead | Candidate account | Likely remainder |
|---|---|---|---|---|
| Position | slot, last slot, order of others | all slots; task-dependent part | E1: which structural facts; E2-E3: order sensitivity relative to particular companions | Llama's gap, which the table barely closes |
| Companions | which companion; mostly additive by type pair | strong pairs | E2-E3: instruction-specific interference beyond the type-pair table | context-dependent departures |
| Appending | count; identity of the added instruction | small edge | E2-E3: target's load sensitivity, added instruction's disruptiveness | little on the Gemma models (remaining gap about 0.02) |

Proposed exhibits. Main text: one figure with three panels (one per factor) showing R2 of the real shift for text,
text + structure, + type-level pairwise behaviour, + exact-level behaviour, and the same for the probe; one small
panel with the transfer curve by count. Appendix: structural block increments (E1), reliability and coverage
tables (E0), decomposition of the pairwise table, by-type-pair concentration, registered-pair values.

The structural / behavioural distinction would be stated as: the table tells a predictor where the instruction is
and what surrounds it, and (through per-type heads) what that has meant on average for instructions of that type;
the behavioural reference tells it what this particular instruction did in simpler lists. Both references built
from generated responses are explanatory yardsticks, not improvements to the pre-generation predictor.

## 6. Decisions needed before implementation

1. Approve E0-E4 on training pools (CPU, about a day including write-up).
2. Whether a single exploratory held-out run (E5) is acceptable in principle for the exact-level companion analysis,
   given that it cannot be developed on training pools.
3. Whether the restricted support (scored contrasts from lists of three or more) is acceptable for these analyses.

## 7. Status on 2026-12-04 (training pools; exploratory; not yet in the ledger or on the master page)

Run: E0 (`explain_ref_build.py`, `explain_ref_reliability_train.csv`), E2 and E3 (`explain_ref_eval.py`,
`explain_ref_eval_train.csv` gated, `_ungated.csv`), E4 (read from the saved registered tables), E1 structure-only
rungs for all models and text rungs for Llama (`explain_fit_blocks.py`, `explain_blocks_eval.py`,
`explain_blocks_eval_train.csv`); text rungs for the Gemma models still fitting. E5 not run.

Changes to the plan made while implementing:
- Token distance dropped: the structure block every predictor receives already contains the target's token distance
  to the end of the prompt, its token length and the prompt's token count.
- The reference is given to a predictor on the shift (within cells, out of fold by pool), as planned. Two earlier
  implementations were discarded and are not saved as results: a row-level fit (degraded every predictor) and a
  shift-level fit without centring the cross-fitted type tables within cell and fold (fold artefact).
- Six properties, as framed by the owner: placement and order (position), load and addition-specific interference
  (appending), general disruptiveness and pair-specific compatibility (companions). Blocks P, O, L, D, G in the
  tables; `tALL` is the type-level version of all of them; `0+X` is the reference alone.
