# Plan: what explains the remaining probe advantage for position (task-dependent) and companions (task-averaged)

Status: PROPOSAL for review (2026-12-05). Implemented so far: a design, coverage and reliability audit
(`pilots/results_page_v2/explain_pc_audit.py`) and a sensitivity check for the non-converged heads
(`explain_convfilter.py`). Both use training pools only, score no new predictor and fit nothing. No experiment below
has been run, no held-out pool has been read, and no generation has been started.

Note: the request text ended mid-sentence at "4. Whether the experiment". This document answers the four questions
it could read (established / adds / meaningful / feasible with our data) and adds a recommendation for each.

Model order: Llama-3.1-8B / Gemma-2-2B / Gemma-2-9B. "Text" and "probe" are the table-augmented pair (B2+T, H2+T).
Advantages are noise-free squared-error reductions x1e3 on the probability-shift scale (`explain_b3_train.csv`).

## 1. Facts from the audit that change the design

All numbers: training pools, tables `explain_pc_audit_{types,companion_design,position_ref,companion_ref}_train.csv`,
`explain_b3_train.csv`, `explain_blocks_nonconverged_train.csv`.

**F1. How much of each target component anyone predicts.** Share of the noise-free component captured:

| Component | Text + table | Probe + table | Unexplained by the probe |
|---|---|---|---|
| Position, task-dependent | 0.030 / 0.008 / 0.035 | 0.157 / 0.060 / 0.130 | 0.84 / 0.94 / 0.87 |
| Companions, task-averaged | 0.489 / 0.385 / 0.237 | 0.542 / 0.430 / 0.297 | 0.46 / 0.57 / 0.70 |

The two targets are different problems. For task-dependent position the text predictor captures almost nothing
and the probe a little; the question is what the probe's small foothold is. For task-averaged companions both
capture a lot and the probe adds 5-6 points.

**F2. Pool design of the instruction types.** Every pool has ten instructions: seven "core" types that are in all
50 pools (placeholders, bullets, title, forbidden words, letter frequency, no comma, quotation) plus exactly one
case instruction (capital-word frequency, all capitals or all lowercase), one keyword-count instruction (existence
or frequency) and one length instruction (paragraphs, sentences or words). Consequences:

- Two length instructions never share a list. Word limits are 111 to 482 and bullets 1 to 5. The "20 words and 10
  bullets" kind of length competition does not exist in this dataset.
- Five types have no parameter (title, no comma, quotation, all capitals, all lowercase). Pairs among them cannot
  show parameter-specific compatibility.
- Provable contradictions between instructions were removed when pools were built (`src/mife/feasibility.py`), so
  hard lexical conflicts (a required word that is forbidden) do not occur.
- A non-core type pair shares few pools (for example all capitals with keyword existence: 7 pools; about 5 or 6
  in any training fold). The structure table has to learn those type relations from very little data.

**F3. Companion swaps.** 8,500 exact swaps (target, companion pair) per model across 1,063 type combinations; the
median type combination occurs in 7 pools; 53% of swap rows are in combinations with at least 10 pools. Each exact
swap occurs at exactly one list length and inside one fixed remainder of the list (about 20 orderings per task).
So on training pools an exact pair's effect cannot be separated from the rest of its list, and parameters are
tied to pool identity (one instance of a type per pool). Only 3% of swap rows have no parameter anywhere; 88% have
a parameterised companion.

**F4. Measurement reliability is not the binding constraint.** Split-half reliability with 5 responses:

| Reference | Llama | Gemma-2B | Gemma-9B |
|---|---|---|---|
| Task-specific placement (last minus first), k = 2 only | 0.45 | 0.56 | 0.49 |
| same, k = 2-3 | 0.67 | 0.76 | 0.72 |
| same, k = 2-4 | 0.81 | 0.85 | 0.85 |
| Task-specific placement slope, k = 2-4 | 0.89 | 0.90 | 0.93 |
| same, all list lengths | 0.995 | 0.995 | 0.995 |
| Exact-pair companion difference at k = 2, task-averaged | 0.88 | 0.86 | 0.85 |
| same, beyond the type-pair table | 0.77 | 0.81 | 0.82 |

The earlier low reliabilities (0.4-0.7) were for doubly-centred quantities that also subtract the
single-instruction rate. The direct swap difference does not need that subtraction. Going from 5 to 20 responses
is not needed for either reference, with one exception: a task-specific placement reference from k = 2 alone.

**F5. Coverage is the binding constraint for exact pairs.** All 45 pairs per pool are needed as two-instruction
references; 10 exist. Filling the gap means 10,500 new prompts and 52,500 responses per model at 5 per prompt.

**F6. Non-converged heads.** Not only the block refits: the main B2+T fit has 2 of 75 fold-by-type heads at the
iteration cap in every model, and H2+T has 1 on Gemma-9B. See section 6 for the sensitivity result.

## 2. Two locator analyses that should come first

Both use existing predictions on training pools, fit nothing, and reconcile exactly with the current split. Each
decides whether the experiments after it can succeed at all.

### L1. Position: is the task-dependent advantage about level or about sensitivity, and does it persist across lists?

**L1a. Level versus sensitivity (the probability-scale question, asked of the predictors themselves).**
If moving an instruction shifts the log-odds by the same amount for every task, the probability shift still
differs by task, because it scales with p(1-p). A predictor that knows each task's risk level better will then
predict task-dependent positional shifts better without knowing anything task-specific about position. The probe
is known to hold the level better (the context-averaged task-instruction advantage).

Test: two hybrid predictors per prompt, built from saved predictions on the log-odds scale. Hybrid A takes the
probe's level for each (task, instruction, list) and the text predictor's position profile around it. Hybrid B is
the reverse. Scored on the same contrasts and the same task-dependent component.

- If hybrid A recovers most of the advantage: the task-dependent positional advantage is a consequence of the
  level advantage already analysed with the four properties. P1-P3 would then be re-explaining a known result,
  and the right statement for the paper is that the positional advantage is inherited.
- If hybrid B recovers it: the probe carries task-specific positional sensitivity on the log-odds scale. P1 and P2
  are then well motivated.
- A mixture gives the two shares, with intervals.

**L1b. Persistent versus list-specific.** A (task, instruction, k, slot pair) contrast exists in k different
lists (2 to 9). Split the task-dependent deviation into its mean over those lists and the list-specific
remainder, with the same exact identity as the current split. Any property of the task and the instruction (P1)
and any task-specific reference (P2) can only explain the persistent part. If the advantage is mostly
list-specific, P1 and P2 are capped low before they start.

### L2. Companions: type relation, exact instance, or ordering? (this is your C3, made exact)

Split the task-averaged companion component in three nested levels:

1. the mean of each type combination (target type, the two companion types, list length) over pools;
2. the exact swap's deviation from that mean (exact instructions and parameters, together with their pool and the
   rest of their list, which F3 says cannot be separated on training pools);
3. the ordering-specific remainder within an exact swap.

Report the probe's advantage at each level, in absolute terms and per unit of noise-free variation at that level
(so that pairs with more variation do not look special merely for that reason), and break level 1 down by how many
pools the type combination has. Level 1 is computed leave-one-pool-out and, as a cleaner check, on core-type
combinations that exist in all 50 pools.

- Advantage mainly at level 1 and concentrated in rare type combinations: the probe knows type relations the table
  cannot learn from 5 to 7 pools. Parameter-aware features (C2) and exact-pair references (C1) would not help; the
  finding is "relations between instruction types without having to learn them from outcomes".
- Advantage mainly at level 2: exact-instance information matters. C1 and C2 are well motivated, with the stated
  caveat that parameters, pool and remainder of the list are tied together.
- Advantage mainly at level 3: neither C1 nor C2 can explain it; it belongs with the arrangement effects.

## 3. Assessment of each proposed experiment

### P1. Natural tendencies and single-instruction compliance as moderators of positional sensitivity

- **Established.** The four properties overlap with 0.58 / 0.53 / 0.59 of the context-averaged advantage (C3.15).
  Position-by-task interaction exists and the probe predicts it better (frozen statement P4). Nothing yet links
  the properties to the positional shift.
- **Adds.** Whether a task-instruction property modulates how much the instruction suffers from placement.
- **Meaningful.** Yes, but the floor effect you describe is the leading alternative, and it is strong here: the
  properties were chosen because they predict the level. Hence L1a first.
- **Feasible.** Yes, with existing features and no generation. Design: within each registered cell (type, k, slot
  pair), regress the task-centred shift on the task-centred property, with the coefficient tied across cells as
  (property x the type's average shift for that cell, cross-fitted by pool) and (property x relative slot
  distance). Two terms per property per type, fitted on the shift, out of fold by pool, as in `explain_ref_eval.py`.
  Control: the scale-expected shift (the type's average log-odds shift applied at the task's own level) enters
  first; a property counts only for what it adds beyond it. Level 2 as specified: add to both table predictors,
  report component advantage before and after, both predictors' own gains, joint and individual blocks.
- **Recommendation.** Run after L1, only if hybrid B carries a material share and L1b shows a persistent part.

### P2. Task-specific positional sensitivity that transfers across instruction counts

- **Established.** Type-level placement transfers weakly (C2.10); exact-instruction placement, pooled over tasks,
  closes none of the gap (C2.11). Task-specific references have not been tried.
- **Adds.** Whether the task-dependent pattern at low counts recurs at high counts.
- **Meaningful.** Yes as a persistence test. It is a "where" result, not a "what" result: the reference is the
  outcome's own persistent component measured elsewhere, so both predictors will gain from it by construction and
  gap closure says the advantage lies in a persistent task-by-instruction-by-placement component. P1 is what would
  name the information.
- **Feasible.** Yes, with existing generations. k = 2 alone is not adequate: reliability 0.45-0.56, and reversing a
  two-instruction list changes boundary status and companion order at once. Recommended reference: placement
  slope from k = 2-4 (reliability 0.89-0.93), scored on k >= 5, all outcomes disjoint by construction. Sensitivity
  version: slope from all other chains of lists (leave-one-chain-out), scored on k >= 3.
- **Recommendation.** Keep, as the transfer complement of L1b. Cheap once L1b exists.

### P3. Prompt placement and response organisation ("response scope")

- **Assessment.** Not defensible as a separate experiment with these 15 types. Only quotation is checked at both
  ends of the response; the title checker accepts a title anywhere; there is no ending-phrase or postscript type.
  Any scope category is a function of the instruction type, and every evaluation cell and every head is already
  type-specific, so scope adds nothing beyond type identity for average effects. For task-dependent effects it
  reduces to "organisation x placement, pooled over a hand-made group of types", which is P1 with fewer
  parameters and an arbitrary grouping.
- **Recommendation.** Drop as an experiment. P1's per-type results will show whether the organisation property
  matters for the structural types (bullets, paragraphs, title, quotation); that is the defensible version.

### C1. Exact-instruction behavioural compatibility

- **Established.** Instruction-level references pooled over companions close none of the gap (C2.11). The exact
  swap comparison itself has never been tested on training pools (no swap has both references, F5).
- **Adds.** The first direct test of exact-pair compatibility beyond type relations.
- **Meaningful.** Yes, conditional on L2 putting the advantage at level 2.
- **Feasible.** Not on training pools today. Options:

| | Expand training pools | One held-out analysis under a frozen specification |
|---|---|---|
| Coverage | all 45 pairs in 50 pools after generation | all 45 pairs in 22 pools now |
| Cost | 52,500 responses per model (157,500 for three), plus verification; 5 per prompt suffices (F4) | none |
| Reliability of the reference | 0.77-0.82 beyond type (measured) | same construction; not measurable before opening |
| Scientific standing | develop on training pools, then confirm held-out: the normal standard | exploratory; the reference's coefficient must be cross-fitted across 22 held-out pools, and there is no replication set |
| Risk | time before the deadline; breaks the current no-generation rule | uses held-out pools for development |

- **Recommendation.** Decide after L2 and C2'. If L2 points to level 2, the held-out analysis is the only option
  that fits the deadline, and its specification should include the split of the reference into general
  disruptiveness of each companion and the pair-specific remainder. If time allows after the deadline, the
  expansion gives the stronger result. Twenty responses per prompt are not needed.

### C2. Interpretable reasons why exact instructions interfere

Checked against the 15 types, their parameters and the released checkers:

| Candidate | Verdict | Why |
|---|---|---|
| A. Competition over response length, as two length requirements | Drop | No such pairs (F2) |
| B. Structural interference | Type-level only | Title, quotation and no-comma have no parameters; the table already has each companion type before and after. Parameterised structure (bullets 1-5, paragraphs 1-5, placeholders 1-4) varies little |
| C. Lexical interference | Mostly absent | Contradictions removed at construction. What remains is mechanical: a required keyword or placeholder adds letters, capitals or commas that a count-based checker reads |
| D. Reinforcement | Real, same mechanism as C with the opposite sign | For example a shorter response helps "letter fewer than n times" |

What the checkers show is one mechanism, not four: **complying with one instruction changes response statistics
that another instruction's checker reads** (length, letter counts, capital words, commas, case, line structure).
This is the form that length competition, lexical interference and reinforcement take in this dataset, and it is
parameter-specific where it matters most (letter frequency: 22 letters, thresholds 2-10, both directions, present
in every pool).

**Proposed measure, C2': incidental compliance.** For target A and companion B in task t, run A's released checker
on the stored responses to the prompt with B alone (k = 1, 5 responses per task, 15 per pool). The feature for a
swap of B for C is the difference in A's violation rate between B-alone and C-alone responses.

- Objective: it is the checker itself; no categories, no scores chosen by us.
- Exact-instruction and parameter aware, directed, and signed (reinforcement is a negative value).
- Complete coverage on training pools now (every instruction has k = 1 responses), no new generation.
- It uses stored text and released checkers, as the natural-propensity property already does; it does not change
  any stored verification label. It is a generation-assisted reference, not a prompt-only feature.
- Known blind spot, by construction: targets that require adding something (title, placeholders, bullets, required
  keywords) are violated in nearly all single-instruction responses of another instruction, so the feature is
  constant for them. It speaks to count, case, punctuation and forbidden-word targets. The blind spot is where C1
  would have to carry the argument.

A prompt-only version exists for one family and is worth including as a second, small block: the letter budget
(threshold relative to the letter's frequency in the task's natural responses) crossed with whether the companion
lengthens or shortens responses.

- **Recommendation.** Replace C2 A-D by C2' (plus the letter-budget block), conditional on L2. Level 1: does it
  predict the task-averaged companion shift beyond the type-level table? Level 2: both table predictors, component
  advantage before and after.

### C3. Is the advantage where parameters could matter?

Adopted as L2 above, with two changes: the comparison is per unit of available variation, and the alternative
"type relations the table cannot learn from few pools" is tested alongside "exact parameters matter".

### Appending

No separate investigation. If P1 is run, the same moderator design applies to Llama's task-dependent append
advantage (0.52) at no extra cost; if C2' is run, the same feature applies to the added instruction. Both are
reported as secondary and only if the primary result is positive.

## 4. Recommended order and decision rules

| Step | What | Cost | Runs if |
|---|---|---|---|
| 1 | L1a, L1b, L2 | about 2 hours, no fitting | you approve |
| 2 | P2 (transfer reference) | about 1 hour | L1b shows a persistent share (per model) |
| 3 | P1 (moderators, with the scale control) | about 2-3 hours | L1a leaves a sensitivity share (per model) |
| 4 | C2' (incidental compliance, letter budget) | about 3 hours | L2 puts a share at level 2 (per model) |
| 5 | C1 held-out, frozen specification | 1 hour after the specification | L2 level 2, and your decision |
| - | P3; C2 A as stated; 20 responses per prompt | dropped | |

Decision rule (revised 2026-12-05 after review; the first draft required a quarter of the component's advantage in
two of three models, which was too strict: several components exist in one model only, for example the
task-dependent companion advantage, so a two-of-three rule could never be met there).

- **Whether to run a follow-up step** is decided per model. A step runs for every model in which the locator share
  it depends on has a pool-bootstrap interval excluding zero, Holm-adjusted across the three models. The steps are
  cheap, so the gate only screens out components that are not there.
- **How a result is labelled** is separate from the gate. "General": the interval excludes zero in at least two
  models with the same sign. "Model-specific": it excludes zero in one model after the Holm adjustment across
  models and properties, and the other models are reported beside it, including where they contradict it.
- **Size is reported, not thresholded**: absolute amount closed (x1e3), share of the component, share of the total.
  A large share of a negligible advantage is described as such.
- A model-specific finding is exploratory until it replicates on held-out pools; it is one of 3 models x several
  properties, so it carries more risk of being chance than a general one.

## 5. Reporting and controls (applies to every step)

- Primary endpoint: the task-dependent component for position, the task-averaged component for companions; the
  other component and the total as secondary; components reconcile with the total to numerical precision.
- For each property: component advantage before and after, share of the component and of the total closed, each
  predictor's own change, pool-bootstrap intervals, coverage and reliability, by model and by type or type
  combination. A probe that gets worse is not counted as closure. Standalone contributions are not added up.
- Reliability gate 0.70 (existing rule). A property that fails the gate is reported as inconclusive, not negative.
- Pool-level cross-fitting; reference and scored outcomes disjoint; Holm adjustment across the properties tested
  within a step; convergence of every refit reported with the result.
- Level 3 (decoding a property from the hidden state versus the text embedding) only for a property that passes
  Level 2.
- Everything is exploratory, training pools only, until a specification is frozen and you approve a held-out run.

## 7. Step 1 results (2026-12-05; training pools, exploratory; claims C2.14, C2.15)

Scripts `explain_l1.py`, `explain_l2.py`, `explain_nested.py`; tables `explain_l1_train.csv`, `explain_l2_train.csv`
and their reconciliation tables (all identities hold to 1e-16). Advantages x1e3, Llama / Gemma-2B / Gemma-9B.

**A correction that came out of this step.** With three tasks per pool, the three-task average still contains a
third of the task-specific variation. Unbiased components: task-specific = 1.5 x task-dependent; task-general =
task-averaged - 0.5 x task-dependent. The table in section 1 of the request therefore understates how
task-specific the remainder is. Corrected, after the structure table:

| Factor | Task-general | Task-specific |
|---|---|---|
| Position | 0.05 [-0.12, 0.24] / 0.35 [0.18, 0.51] / -0.01 [-0.21, 0.20] | 1.17 [0.88, 1.46] / 0.61 [0.41, 0.82] / 0.71 [0.40, 1.04] |
| Appending | 0.27 [0.12, 0.43] / 0.49 [0.28, 0.69] / 0.47 [0.11, 0.88] | 0.78 [0.55, 1.04] / 0.04 [-0.27, 0.33] / 0.23 [-0.00, 0.48] |
| Companions | 0.68 [0.29, 1.04] / 1.31 [0.84, 1.78] / 0.84 [0.20, 1.58] | 1.25 [0.73, 1.80] / 0.14 [-0.25, 0.51] / 0.34 [-0.01, 0.67] |

**L1a (position, task-specific part).** From the risk level: 0.69 [0.48, 0.91] / 0.26 [0.15, 0.37] / 0.30 [0.18,
0.43]. From sensitivity to placement: 0.48 [0.27, 0.71] / 0.34 [0.18, 0.52] / 0.41 [0.16, 0.68]; one-sided p at
most 0.0003 in every model, so the gate holds in all three after the Holm adjustment. Level share 0.59 / 0.43 /
0.42 (0.50 / 0.57 / 0.48 with the list-level definition).

**L1b.** 0.73 / 0.74 / 0.86 of the task-specific positional advantage recurs across lists (0.68 / 0.71 / 0.85
for counts 2 to 9). Gate holds in all three models.

**L2 (companions).** Type combination 0.22 / 0.26 / 0.19, none distinguishable from zero; both predictors capture
0.89 to 0.95 of type-level variation. Exact swap (task-general) 0.35 [-0.09, 0.96] / 0.89 [0.06, 1.87] / 0.62
[-0.07, 1.81]; one-sided p 0.050 / 0.019 / 0.038, so no model passes after the Holm adjustment. Ordering 0.11 /
0.16 / 0.03. Task-specific and the same in every ordering 1.13 [0.62, 1.68] / 0.00 / 0.34 [0.00, 0.67].
By target (total advantage): quotation 8.56 / 10.29 / 7.25, title 5.91 / 1.98 / 0.00, bullets 3.97 / 4.85 / 2.93,
no comma 3.35 / 4.79 / 1.53, letter frequency -1.85 / -5.83 / -6.20. Targets without a parameter carry it.

**What this decides.**

| Step | Outcome of the gate | Recommendation |
|---|---|---|
| P2 (transfer of task-specific placement) | passes, all three models | run |
| P1 (four properties as moderators) | passes, all three models | run, on the sensitivity part, with the level entered first |
| C2' (incidental compliance) | exact-swap level not established in any model; and the advantage is on targets where C2' is constant (quotation, title, bullets) | do not run as designed |
| C1 (exact-pair behaviour, held-out) | same gate; Gemma-2B is the only model with an unadjusted interval above zero | owner's decision; low expected yield |
| Parameter-specific compatibility (C2 A-D) | advantage is on targets without parameters | drop |
| New, from L2 | the companion advantage is about four format targets | a by-target account is the informative next step for companions |

## 8. P2 and P1 results (2026-12-05; training pools, exploratory; claims C2.16, C2.17)

Script `explain_p12.py`; tables `explain_p12_train.csv`, `explain_p12_by_type_train.csv`,
`explain_p12_reliability_train.csv`, `explain_p12_holm_train.csv`. Task-specific positional component, lists of
five or more instructions, x1e3, Llama / Gemma-2B / Gemma-9B. Advantage before: 1.43 / 0.51 / 0.74.

| Given to both predictors | Advantage closed | Text's own gain | Probe's own gain |
|---|---|---|---|
| Observed risk level | 0.70 [0.35, 1.06] / 0.06 [-0.08, 0.17] / 0.17 [0.04, 0.30] | 0.72 / 0.49 / 0.41 | 0.02 / 0.43 / 0.24 |
| Placement reference from 2-4 instructions (P2) | 0.40 [0.26, 0.55] / 0.07 [0.03, 0.11] / 0.34 [0.17, 0.51] | 0.96 / 1.13 / 0.62 | 0.56 / 1.06 / 0.29 |
| same, beyond the level | 0.07 [-0.08, 0.22] / 0.05 [0.02, 0.08] / 0.23 [0.10, 0.38] | | |
| Organisation, beyond the level (P1) | 0.22 [0.12, 0.31] / 0.09 [0.04, 0.13] / 0.16 [0.08, 0.24] | 0.34 / 0.36 / 0.15 | 0.13 / 0.27 / -0.01 |
| Length, beyond the level | 0.01 / -0.00 / 0.02 | | |
| Natural propensity, beyond the level | -0.02 / -0.02 / -0.02 | | |
| Single-instruction compliance, beyond the level | 0.01 / -0.00 / 0.01 | | |
| Level + reference + four properties | 0.92 / 0.12 / 0.41 (share 0.65 / 0.24 / 0.55) | | |

Level 1: the reference alone captures 0.12 / 0.13 / 0.11 of the task-specific variation (text + table 0.04 / 0.01
/ 0.03; probe + table 0.20 / 0.06 / 0.14). Organisation passes Holm across four properties in every model (0.002 /
0.006 / 0.002). By target the advantage is on title (Llama), quotation, bullet lists and paragraphs; the level
closes most of the title part on Llama; organisation works on bullet lists and paragraphs.

## 9. Organisation and placement: the behaviour (2026-12-05; training pools; claim C2.18)

Script `explain_org.py` (+ `explain_org_text.py`); tables `explain_org_train.csv`, `explain_org_text_train.csv`,
`explain_org_examples_train.csv`. Bullet-list instruction, 50 pools, lists of three or more; tasks ranked within
pool by the list-likeness of their natural answer. Violation rate first / interior / last slot:
least list-like 21 / 19 / 17% (Llama), 36 / 21 / 18% (Gemma-2B), 12 / 7 / 7% (Gemma-9B);
most list-like 24 / 34 / 37%, 21 / 21 / 25%, 12 / 18 / 25%. Most-minus-least difference in the slope on the
relative slot: 0.16 / 0.21 / 0.17, all intervals above zero; present among interior slots (0.15 / 0.20 / 0.16);
survives the log-odds scale and the adjustment for starting risk (0.22 / 0.40 / 0.20 per unit of list-likeness).
Failures: prose-like task with the instruction first = no bullets (4.7 / 27.8 / 5.7% of responses, falling to
3.4 / 7.7 / 0.9% when last); list-like task with the instruction last = too many bullets (32.4 / 13.7 / 22.7%,
against 18.3 / 5.2 / 6.4% when first). Paragraphs (17 pools): opposite sign, clear on Llama only.
Consequence for the specification: statement S5 added to the draft (five-statement family). Apply mode
implemented and verified (METHODOLOGY 2.10).

## 10. Held-out run (2026-12-05; frozen specification; claim C2.19)

`pilots/results_page_v2/PRESPEC_position_explanations.md` (sha256 12a16c8f, hashed 22:02:14Z), run after the
owner's go; table `explain_pos_spec_summary_test.csv`. Held-out estimate [interval], Holm-adjusted p across the five
statements of a model, Llama / Gemma-2B / Gemma-9B:

| Statement | Held-out | Adjusted p | Outcome |
|---|---|---|---|
| S1 task-specific advantage after the table | 1.36 [0.89, 1.84] / 0.60 [0.34, 0.87] / 0.38 [0.12, 0.69] | 0.0005 / 0.0005 / 0.004 | general (three models) |
| S2 sensitivity part | 0.46 [0.10, 0.83] / 0.32 [0.18, 0.46] / 0.29 [0.13, 0.45] | 0.007 / 0.0005 / 0.002 | general (three models) |
| S3 organisation beyond the level | 0.21 [0.08, 0.35] / 0.13 [0.08, 0.19] / 0.12 [-0.01, 0.26] | 0.002 / 0.0005 / 0.068 | general (Llama, Gemma-2B) |
| S4 short-list placement reference | 0.23 [0.07, 0.42] / 0.04 [-0.03, 0.10] / 0.13 [-0.02, 0.29] | 0.004 / 0.136 / 0.068 | model-specific (Llama) |
| S5 bullet-list direction | 0.09 [-0.04, 0.19] / 0.36 [0.20, 0.58] / 0.17 [0.07, 0.28] | 0.077 / 0.0005 / 0.002 | general (Gemma-2B, Gemma-9B) |

The first execution of the held-out path ran without error.

Secondary (pointwise). Full held-out design: S1 1.28 / 0.83 / 0.67, S2 0.50 / 0.51 / 0.52, S3 0.15 / 0.10 / 0.17,
S4 0.57 / 0.08 / 0.41 (all adjusted p below 0.05), S5 0.10 (p 0.070) / 0.40 / 0.16. Non-converged heads dropped:
unchanged on Llama and Gemma-2B; Gemma-9B S3 0.13 (adjusted p 0.047), S4 0.18 (0.044). After all runs the
specification, the scripts and the coefficient files still match their frozen hashes.

## 6. Non-converged heads: sensitivity result (done)

Heads at the iteration cap, training-pool out-of-fold fits (`explain_blocks_nonconverged_train.csv`): B2+T 2 of 75
in each model; H2+T 0 / 0 / 1; structure-only table 0 / 2 / 0; block refits 0 to 2 each. Sensitivity: every
contrast whose target (instruction type, fold) was served by such a head in any of these fits was dropped (5% /
10% / 8% of contrasts) and both analyses were rerun (`MIFE_EXCL_NONCONV=1`; tables
`explain_blocks_eval_train_convcheck.csv`, `explain_b3_train_convcheck.csv`, summary
`explain_convcheck_summary_train.csv`).

- Structure steps (C2.9): all 153 increments stay inside their original intervals; the largest change is 0.011 of
  R2; the model-specific pattern is unchanged. One interval moves from touching zero to just above it (the probe's
  own gain from the table on Gemma-9B companions).
- Task split (C2.13): all 81 advantages and closure values stay inside their original intervals. The table still
  closes only the task-averaged part. Remaining advantages are slightly larger without the affected cells.

Not covered: the held-out fits have their own non-converged heads (`explain_fit_test_convergence.csv`); checking
them means reading held-out outcomes and needs your approval.
