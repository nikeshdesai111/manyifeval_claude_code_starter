# Paper outline — DRAFT v2 (open decisions settled 2026-12-03; section content still a proposal)

Built from `paper/PAPER_STRATEGY.md` v3 and `paper/FIGURE_PLAN.md`. Target: 9 content pages, NeurIPS style (decided 2026-12-03; the NeurIPS 2026 deadline has passed, venue to be chosen). Terms: "instruction", "instruction type"; predictors B1, B2, H1, H2. Each section lists the
reader's question, what it must deliver, exhibits, and what is deferred. Page estimates include exhibits.
**[open]** marks choices for Nicky; everything else follows decided items.

## Results order (the main structural proposal)

The results follow the abstract's order, so the reader meets the claims in the order they were promised:

1. compliance collapses with k →
2. the probe ranks violations better than text (Evaluation 1) →
3. four factors move risk, and the probe tracks the shifts better under all four (Evaluation 2) →
4. task: the largest, mostly instruction-specific, and where the probe gains most.

The alternative (all descriptive factor results first, then all predictor results, as on the story page) delays the
main claim to page 6 and splits each factor's effect from its prediction. Under the lean decision, the descriptive
factor results are short enough to sit with their prediction results in 5.3.

---

## Abstract (≈ 240 words)

Trimmed working draft in `PAPER_STRATEGY.md` §8 (decided 2026-12-03 to trim).

## 1. Introduction (≈ 1.1 pages)

Reader questions: what fails? why does it matter before generation? what is known? what is missing? what did you
do, and what did you find?

- ¶1 The failure, concretely: a request with several simple instructions; compliance with all of them collapses as
  they accumulate (one number pair from ManyIFEval extended to ten; our 74–87% → under 4%).
- ¶2 Why before generation: a violation found afterwards costs the full response and a retry; agentic actions may
  already have been taken; most real instructions have no checker. Verifiable instructions make a forecast
  measurable. (Motivating citations, verified.)
- ¶3 What is known, credited exactly: compliance falls with instruction count and depends on order; probes on
  pre-generation states predict single-instruction compliance and expected success; prompt-only predictors can
  forecast a model's behaviour. Open question: whether the model's own state adds anything beyond a reader of the
  prompt text, per instruction, when the prompt context changes.
- ¶4 Why this is hard to answer: in ordinary prompts, number, order, companions and task change together, and any
  predictor can exploit which instruction is present. Hence a controlled design and matched text baselines.
- ¶5 What we did (one paragraph around the design idea) and what we found (three findings with one number each:
  within-type ranking; all four factors; task 2–8% vs 15–26%).
- Contributions: the four bullets of `PAPER_STRATEGY.md` §4.
- Figure 1 (design) placed on page 2 as a teaser (decided 2026-12-03); Section 3 refers back to it.

## 2. Related work (≈ 0.6 page; after the introduction, decided 2026-12-03)

Organised by idea, each paragraph ending with the specific difference:
- Multi-instruction compliance benchmarks and order effects (IFEval, ManyIFEval, FollowBench, IFScale, MOSAIC,
  order/position studies, Lost in the Middle).
- Predicting behaviour from internal states (Heo et al.; Ashok & May; Lugoloobi et al.; SAT Probe; truthfulness and
  knowledge probes).
- Prompt-only prediction and conditional probing (expected-reward prediction from prompt embeddings; routing;
  Hewitt et al. 2021 control and conditional probing; Belinkov).
Verification: every description checked against the paper (`NEED.pdf` corrections; `research-writing`
`references/verification.md`).

## 3. Setup and controlled design (≈ 1.4 pages)

Reader questions: what exactly is predicted, from what? how are the four factors separated? what is train and test?

- 3.1 Problem: prompt = task + ordered list of k instructions; target p_i(x) = probability that a sampled response
  violates instruction i; estimated from 5 responses scored by the official verifiers; forecast made from the
  prompt and one forward pass, before any response. (Minimal notation, `project_science.md` §2.)
- 3.2 Design, purpose first, with one running example (instructions A–J of one pool): pools of three tasks sharing
  ten instructions (task contrast); cyclic chains (count and companion contrasts); balanced orders (position
  contrast); all subsets on test pools; satisfiability guaranteed. Then the four contrasts as a fixed/varies list
  (also in the Figure 1 caption). Matches built before outcomes were read.
- 3.3 Data and split: three models, sampling settings in one sentence, scale in one sentence, 50 / 22 pools split by
  pool, the pool as the unit of inference and why. Footnote: Gemma-9B end-of-turn handling; truncation share.
- Exhibit: **Figure 1 (design)**.
- Deferred (Appendix A): ManyIFEval departures and their reasons, component orthogonal arrays and Williams orders
  (near-COA at k = 6, 10), parameter sampling, witness responses, task-family rubric, counts per k and contrast.

## 4. Predictors and evaluation (≈ 1.2 pages)

Reader questions: what does each predictor read? why are the comparisons fair, and where are they not identical?
how is "better" measured, for absolute risk and for shifts?

- 4.1 Feature blocks (S, P, R, H; one line each with what each could carry) and predictors as a table (B1, B2, H1,
  H2, B1+H, B2+H; role). One ridge-penalised logistic head per instruction type, shared by every predictor; grouped
  5-fold CV on the 50 training pools; one layer chosen for H; refit frozen and applied once to the test pools.
  What is shared and what is not (dimension, source, the layer search).
- 4.2 Comparisons: B1 → H1 and B2 → H2 (primary, pre-specified); B1 → B1+H and B2 → B2+H (secondary); comparator →
  candidate, positive favours the candidate; substitution vs addition in one sentence each.
- 4.3 Evaluation 1, who breaks which instruction: NLL per response–instruction outcome (primary), AUROC, with the
  within-type AUROC defined here because the headline uses it.
- 4.4 Evaluation 2, how risk shifts: Δ-MSE on matched shifts, why sampling noise cancels in the difference;
  noise-adjusted effect sizes; noise-free variance explained (R²_true) under a stated control.
- 4.5 Statistics and status: pool bootstrap (paired, 10,000 draws) and jackknife-t; multiplicity policy;
  pre-specified / exploratory / descriptive defined once; the test pre-specification frozen on 2026-11-27.
- Deferred (Appendix B–C): blocks' exact contents, penalty grids, selected layers, recipe hash, encompassing
  regression, double-centring, noise formulas, analysis registry.

## 5. Results (≈ 3.6 pages)

### 5.1 Compliance collapses as instructions accumulate (≈ 0.5)
- Per-instruction violation rises with k; responses following every instruction fall to under 4% at k = 10.
- The all-followed collapse matches the product of per-instruction risks (failures near-independent within a
  response), so per-instruction risk is the right thing to forecast. Bridge: which instructions, and when?
- Exhibit: **Figure 2 (failure)**; per-type change k = 1 → 10 to the appendix if space is short.

### 5.2 The probe ranks violations better than the text baselines (≈ 0.8)
- Pre-specified: H2 vs B2 (and B1 → H1; additions B2 → B2+H) in every model; NLL and within-type ranking numbers.
- Not type identity, base rate or calibration: within-type gain larger than pooled; macro and recalibrated NLL
  unchanged (one or two sentences, exploratory). Uneven by type (one clause).
- Exhibit: **Table 1 (NLL and AUROC levels: structure only, B1, B2, H1, H2 × three models)**; the paired contrasts
  with intervals in the text and the appendix (no predictor figure, decided 2026-12-03).

### 5.3 Four factors move an instruction's risk; the probe tracks the shifts (≈ 1.1)
- Sizes: task > companion > position; cost per added instruction; how many types show each (Table 2).
- One sentence each: last slot riskiest in every model (exploratory, replicated); each added instruction raises the
  others' risk; one companion swap moves risk substantially.
- Pre-specified: H2 predicts the shifts better than B2 under all four, in every model; caveat in the same paragraph
  (H1 worse than B1 for Gemma-2B on adding an instruction and on companions).
- How much of each factor's shifts each predictor explains (paired panel): the gap over text is largest for task.
  Where gains are modest (adding an instruction) and why (much of it is visible in the text), one sentence.
- Exhibits: **Table 2 (factor sizes)** and **Figure 3 (sizes paired with B2 vs H2 predictability)**.

### 5.4 The task effect is instruction-specific, and the probe captures it (≈ 1.0)
- Task is the largest factor; the same exact instruction moves a lot between tasks (one number).
- Shared vs instruction-specific parts (double-centring, explained with a two-task, two-instruction example): the
  instruction-specific part dominates; a single task-difficulty score cannot describe it.
- The probe predicts the instruction-specific part and the shared part better than B2; among instructions of the
  same type and predicted risk, text explains 2–8%, the probe 15–26% (exploratory, replicated).
- Exhibit: **Figure 4 (task: one unselected pool + shared vs instruction-specific SD)**.
- Awkwardness, a short paragraph (decided 2026-12-03): an instruction is awkward for a task when following it is far
  from what the model writes for that task anyway (from rule-free responses); it accounts for a modest part of the
  probe's task advantage (16 / 25 / 16%; exploratory), most remains unexplained, and quotation is not covered by the
  measure. Why a task affects an instruction is left open; no promise about later results. Details in Appendix F.
  (≈ +0.15 page; 5.4 becomes ≈ 1.15.)

## 6. Discussion and limitations (≈ 0.7 page)

- What the findings mean together: the factors that move risk most are where the hidden state adds most beyond the
  text; this is predictive, incremental information (claim ladder), not evidence that the model uses it.
- Uses as future work only (reordering, restating, routing); no claim.
- Limitations by kind: scope (three open models, one decoding setting, ManyIFEval types and tasks, 5 samples);
  inference (22 pools; exploratory analyses chosen after unblinding, specification hashed, replicated on training
  pools); interpretation (no intervention; why a task affects an instruction is not identified; frozen encoder
  baseline, a fine-tuned reader could narrow the gap).
- One sentence (decided 2026-12-03): the exploratory analyses have a confirmation specification frozen on
  2026-12-02 for a separate held-out dataset; no claims about its outcome.

## 7. Conclusion (≈ 0.2 page)

One paragraph: the answer at the right strength and the foundation it lays.

## Appendix (proposed order)

A. Design details and data counts. B. Predictors: blocks, fitting, layers, recipe; selected hidden-state rows 16 /
27 / 21 (Llama / Gemma-2B / Gemma-9B), noting that Gemma-2B's is the last candidate (the final pre-normalisation
state), at the edge of the searched range (decided 2026-12-03). C. Statistics: bootstrap and
jackknife, noise corrections, Δ-MSE, R²_true and the encompassing regression, double-centring, multiplicity, analysis
registry (pre-specified vs exploratory). D. Full Evaluation 1 and 2 tables (all four comparisons, per type, per k).
E. Factors in depth: position (last vs middle by k and type, matched pairs, arrangement beyond the slot), adding an
instruction (shape test, the instruction that was last), companions (pair effects, heatmaps, side and k). F. Task in
depth: spreads within type, families, interaction robustness, awkwardness, shared vs specific decoding. G. Robustness:
truncation, Gemma-9B end-of-turn handling, jackknife-t intervals, types with few pools. H. Compute,
reproducibility, licenses, LLM use. NeurIPS checklist. (Order choice is cut entirely, decided 2026-12-03.)

## Main-text exhibits (proposed)

Figure 1 design · Figure 2 failure · Figure 3 sizes + predictability · Figure 4 task · Table 1 predictor levels ·
Table 2 factor sizes (numbered by first reference, 2026-12-03). Six exhibits; story-page Figures 4 (position) and 6 (predictors) leave the main text and
Figure 7 (order choice) leaves the paper (`FIGURE_PLAN.md`).

## Decisions of 2026-12-03

| # | Decision |
|---|---|
| 1 | 9 pages, NeurIPS style; venue to be chosen (NeurIPS 2026 deadline passed) |
| 2 | Related work after the introduction |
| 3 | Figure 1 (design) on page 2 |
| 4 | No predictor figure; Table 1 and Figure 3 carry the predictor results |
| 5 | Awkwardness: short paragraph in 5.4, details in the appendix |
| 6 | Order choice cut entirely (mentioned at most as future work) |
| 7 | One sentence in Limitations on the frozen confirmation specification |
| 8 | Abstract trimmed (≈ 240 words) |

Budget after these: ≈ 8.95 pages. If it overflows when drafted, the first cuts are related work (to 0.5) and the
k = 1 → 10 per-type panel of Figure 2.

## Length (measured 2026-12-03)

Compiled with `paper/latex/build.py` (NeurIPS 2026 style): the main text ends on page 9 with figure placeholders at
their target sizes and Table 2 removed (see `FIGURE_PLAN.md`). There is no slack: rebuilt figures larger than their
targets, or added text, need an equal cut.

## Still open

Venue. Everything else in the outline is ready for review section by section.
