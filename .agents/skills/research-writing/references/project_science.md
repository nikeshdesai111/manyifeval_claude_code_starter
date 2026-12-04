# Communicating this project's science

How to explain the ideas that make this paper hard to write. Facts here were checked on 2026-12-02 against
`pilots/results_page_v2/METHODS_EXPLAINED.md`, `results/k10_paper/prespec/K10_TEST_PRESPEC.md`,
`results/k10_paper/PAPER_LEDGER.md`, `src/mife/k10paper/cv.py` and `src/mife/k10paper/ev/`. Re-verify any fact
before it enters the paper: designs get amended. No results are recorded here on purpose; they live in tables.

## 1. Terminology (shared with scientific-figures `FIGURE_DESIGN.md` §7)

| Concept | Paper term | Avoid |
|---|---|---|
| A verifiable formatting or content constraint | **instruction** (and **instruction type**, one of 15; **exact instruction** = type + parameters). Decided 2026-12-02 for the paper and figures; project files and this skill still say "rule", which means the same thing | "rule" or "constraint" in paper text; alternating terms |
| Number of rules in a prompt | ***k*** | "instruction count" in one place and "load" in another |
| Slot of a rule in the list | **position** / **slot** 1…*k* (first, middle = 2…*k*−1, last = *k*) | "rank", "index" |
| The other rules in the prompt | **companion rules** | "neighbours" unless adjacency is meant |
| The scored rule in a contrast | **target rule** | |
| Group of 3 tasks sharing one 10-rule pool | **pool** (the independent unit) | "group", "cluster" interchangeably; "S3" |
| Outcome | **violation** of a rule in a response; **violation probability** p of a rule in a prompt | "error", "failure" interchangeably; "accuracy" |
| Feature blocks | **S** structure, **P** prompt embedding, **R** rule embedding, **H** hidden state | |
| Predictors | **B1** = S+P, **B2** = S+P+R (text baselines); **H1** = S+H, **H2** = S+R+H (hidden-state probes); **B1+H**, **B2+H** (additions) | "H2 = S+P+R+H" (wrong; the hidden state replaces P) |
| Comparisons | B1 → H1, B2 → H2 (primary); B1 → B1+H, B2 → B2+H (secondary). Written comparator → candidate; positive favours the candidate | "#2" without the names |
| The four manipulations | **Position**, **Increasing *k*** (adding a rule), **Companion**, **Task** | card letters A–D |
| Two evaluations | **who breaks which rule** (absolute per-rule risk; "Evaluation 1") and **how risk changes** under a controlled edit ("Evaluation 2") | |
| Models | Llama-3.1-8B, Gemma-2-2B, Gemma-2-9B (short forms Llama, Gemma-2B, Gemma-9B); number triplets in this order | |
| Units | **pts** = percentage points of violation probability; NLL in nats per response–rule outcome | "%" for a difference in rates |
| Status | **pre-specified**, **exploratory** (chosen after the test set was opened, specification hashed before the run, replicated on training pools), **descriptive** | "post hoc" as a synonym for exploratory |

If the paper adopts a different term (e.g. "instruction" for rule), change it here and in `FIGURE_DESIGN.md` §7
together.

## 2. Notation (keep minimal; add here before using elsewhere)

| Symbol | Meaning |
|---|---|
| x | a prompt: task text followed by an ordered list of *k* instructions (i_1, …, i_k) |
| p_i(x) | probability that a response sampled from the model violates instruction i in prompt x |
| p̂_i(x) = v/n | its estimate from n = 5 sampled responses with v violations |
| q_i(x) | a predictor's forecast of p_i(x), made before any response is generated |
| Δ, Δ̂, Δ_q | true, observed and predicted change in a target instruction's violation probability between two matched prompts |

Only introduce further symbols (the noise correction, the encompassing regression) if the section that uses them
needs a formula the reader must check; otherwise define the quantity in words and give the formula in the appendix.

## 3. Predicting a probability, not one binary outcome

- The target is a property of the model's response distribution, p_i(x), not whether one particular response
  breaks the rule. Five sampled responses give a noisy estimate. Say this once, early, in plain words, with why it
  matters: a deployment decision (reorder, restate, route) is about the risk before sampling, and a single response
  is a coin flip from that risk.
- Consequences the reader must not misread:
  - NLL and AUROC are computed on response–rule outcomes against the forecast probability; they include
    irreducible binomial noise, so absolute levels have a floor. Interpret differences between predictors, and give
    a reference row (structure only) so levels mean something.
  - Observed changes between two prompts contain sampling noise; effect sizes are noise-corrected, and Δ-MSE
    compares predictors on the same noisy changes so the noise cancels in the difference
    (`references/statistical_reporting.md` §3).
- Do not describe the task as "classifying" violations or report "accuracy" of a probe.

## 4. Before generation, and what a probe result means

- **Why before generation.** Checking after generation means writing the whole response first, sometimes a second
  model call to check, and a retry that can fail again. A forecast from the prompt alone allows acting before any
  cost is paid (reordering or restating a rule, splitting the request, routing, checking only where needed). State
  the motivation as an enabled decision, not as a slogan, and only claim uses that the paper demonstrates (the
  order-choice analysis is the demonstrated one; others are motivation).
- **What "before generation" means operationally:** one forward pass over the prompt; the hidden state at the final
  prompt token (the position from which the first response token is sampled), at one layer chosen by grouped CV.
  Name the token by its position, not as "the first token" (an ambiguous label in prior work).
- **The claim ladder.** Write each probe claim at the highest rung the evidence reaches, and no higher:
  1. *Predictive*: H2 forecasts violations on held-out pools (vs a reference).
  2. *Beyond text (substitution)*: replacing the prompt embedding P by H improves the forecast (B1 → H1, B2 → H2).
  3. *Beyond text (addition)*: adding H to a fixed text predictor improves it (B1 → B1+H, B2 → B2+H). This is the
     conditional-probing question (Hewitt et al. 2021): information usable by this probe family beyond the
     baseline.
  4. *Not reached*: that the model uses this information, that it causes violations, that the model "knows" or
     "anticipates" its failure. No intervention was run. Say so once, plainly, where the reader would otherwise
     infer it (end of the predictor results, and Limitations).
- **Substitution vs addition read differently.** A substitution loss does not mean H lacks information (P may carry
  something H does not); an addition gain is the cleaner "beyond the baseline" evidence. Say which family each claim
  rests on. Which family is primary is an approved decision (see `PAPER_STRATEGY.md`); do not reframe it.
- **Matched, not identical, comparisons.** Predictors share the 15 per-rule-type ridge-logistic heads, S, the
  labels, the penalty grid, the selection rule and the folds. They do not share dimension, source or search budget
  (only H gets a layer search). Never write that predictors "differ only in" the representation, or that they use
  "identical" features or tuning; write "the same heads, structural features, penalty grid and selection rule" and
  list what differs.

## 5. The baselines, and how strong to call them

- B1/B2 read the same prompt with a frozen general-purpose text encoder (BGE-M3) and the same heads; B2 also
  embeds the exact target rule. Their purpose: any signal visible in the prompt text (which rule, which task, which
  companions, where) is available to the baseline, so a probe gain is not just "the prompt says which rule is hard".
- The structure-only predictor is the reference that shows how much is explained by rule type, *k* and slot alone.
- **"Strong" must be earned.** A frozen encoder with a linear head is a fair, matched reader, not the strongest
  possible one; a fine-tuned prompt reader could narrow a gap (Ashok & May use a fine-tuned BERT-large). Describe
  the baseline concretely ("a frozen text embedding of the prompt and of the rule, with the same heads") and let
  the reader judge; "strong" only with evidence of how much it explains over structure only, and the fine-tuning
  caveat in Limitations.
- Credit for knowing the rule type: per-type heads already give every predictor the type. Within-type AUROC and
  macro (equal-type) metrics show the gain is not type identity or base rates; recalibrated NLL shows it is not
  calibration. Use these to pre-empt the obvious objection, in one or two sentences.

## 6. The matched contrasts

- **Why matching.** In ordinary prompts (and in the released ManyIFEval prompts) the number of rules, their order,
  which rules co-occur and the task change together, so their effects cannot be separated. The design creates pairs
  of prompts that differ in exactly one factor. This is the methodological contribution a reader must grasp before
  any result makes sense; give it a figure (the design figure) and one running example.
- **Explain each contrast by what is fixed and what varies**, in one line each, ideally as a table or in the
  design-figure caption:
  - Position: same task, *k*, target and companion set; only the order changes (a slot's risk averages the
    orderings that put the target there).
  - Increasing *k*: same task and exact ordered prefix; one rule appended (the appended rule is not scored).
  - Companion: same task, *k*, target, its slot and every other slot; exactly one companion differs.
  - Task: same exact ordered rules; only the task text differs (three tasks per pool, from different families).
- Matches were built from prompt metadata before any outcome was read: say so; it removes a selection worry.
- Construction details (cyclic chains, component orthogonal arrays and their near-COA exceptions at *k* = 6 and 10,
  Williams orders on the all-subsets test expansion, the witness response that proves satisfiability) belong in
  the appendix; the main text needs only what they guarantee (every rule in every slot equally often; every prompt
  satisfiable; the same configurations under three tasks).
- Departures from ManyIFEval (fresh rule parameters from the released generators, pools of shared rules, balanced
  orders, five samples) are justified by what they make measurable, not by criticising the benchmark.

## 7. Overall prediction vs predicting changes

- These are different abilities. A predictor can rank which rule–prompt pairs are risky (driven largely by rule
  type and task) yet forecast poorly how a specific edit changes a specific rule's risk. Present "how risk changes"
  as a harder, more specific test of whether a predictor tracks the prompt-level context, and tie it to the
  decisions it supports (choosing an order, adding or dropping a rule).
- Report the two evaluations in parallel structure (same predictors, same comparisons, same sign convention) so
  the reader can compare them.

## 8. Position, *k*, companions and task

- **Effect existence vs effect size vs per-type heterogeneity are three different statements.** The pooled average
  of a factor can be small while its per-type effects are large and opposite in sign across types or models. Say
  which one each sentence is about. The heterogeneity is the motivation for per-rule, per-prompt forecasting; do not
  let a small pooled average read as "position does not matter much".
- **Adding a rule** has two parts: the new rule's own risk and the change it causes in the rules already present.
  The analysis scores the latter; say so, and say how the end-of-list (last-slot) effect is separated from it.
- **Task–rule interaction and the removal of general difficulty.** The task changes a rule's risk partly by being
  harder for every rule (a shared task effect) and partly by hurting some rules more than others (the
  interaction). Double-centring a task × rule table removes the task's overall difficulty and each rule's overall
  difficulty, leaving only the interaction. Explain it in words with a small example (two tasks, two rules) before
  any formula. Then the claim "a single difficulty number per task cannot describe the task effect" is exact.
  Never write that the data show tasks are "hard" or rules "fragile": these tasks and rules were not chosen to vary
  in difficulty, so why a task affects a rule is not identified here.
- **Factor sizes are comparable only when computed the same way** (same noise correction, same weighting, same
  unit). An RMS change between two tasks and a standard deviation across tasks differ by about √2; a median over
  types is not a pooled mean. Say which is which when comparing.

## 9. Why gains differ across factors

Modest predictor gains on one factor and larger ones on another are expected and should be explained, not
apologised for. The available explanations, each to be used only if the evidence for this paper supports it:
- **How much real (noise-free) variation there is to predict.** Where little true change exists (e.g. weak
  companion pairs), no predictor can gain much, and a probe can be slightly worse than the baseline there.
- **How much of the change is visible in the text.** When the change is mostly determined by which rule type is
  added or moved, the text baseline already has it, so the probe's margin is small.
- **Concentration.** Gains concentrated in the subsets where the factor really acts (interacting pairs,
  task-sensitive types) are evidence that the probe tracks the effect, not noise; report where the gain is, using
  subsets chosen without the test outcomes.
State the honest version: "real but modest" where it is, with the number, and why.

## 10. Reviewer concerns to pre-empt (check each section against these)

| Concern | Where to answer it |
|---|---|
| The probe just knows which rules are risky (type, base rate) | Methods (shared per-type heads); results (within-type AUROC, macro NLL, risk-controlled encompassing) |
| The baseline is weak | Method (what it reads); results (structure-only reference); Limitations (fine-tuned reader) |
| Unequal capacity and search (dimension, layer search only for H) | Methods, where comparisons are defined |
| 22 independent pools; small per-type subgroups | Statistics paragraph; Limitations |
| Exploratory analyses chosen after unblinding; forking paths | Status labels; registry in the appendix; confirmation spec on the second dataset (only as far as `PAPER_STATUS.md` allows) |
| Pre-specified comparisons not reported (e.g. the attention comparisons dropped on 2026-12-02) | A decision for the user: how and where to disclose. Do not omit silently. |
| One decoding setting; 5 samples | Setup; Limitations |
| Truncation; Gemma-9B end-of-turn cut; features computed on a different backend from generation | Setup footnote or appendix; Limitations if material |
| Near-COA orders at *k* = 6, 10; task families confounded with task texts | Appendix design; one clause where a family result is stated |
| Causal reading of probes | §4 claim ladder |
| Generalisation beyond these rule types, tasks, models | Limitations; scope sentence in the introduction |

## 11. Limitations without self-sabotage

- State each limitation as: what it is → what claim it affects → how much (if known) → what would resolve it. Do
  not attach a limitation to claims it does not affect.
- Separate limitations of scope (rule types, tasks, models, decoding) from limitations of inference (22 pools,
  exploratory status) and of interpretation (predictive, not causal).
- A limitation that the design already addresses is a strength; say it in Methods, not in Limitations.
- Do not end the paper on limitations; do not pre-announce future datasets as if their results were known
  (`paper/PAPER_STATUS.md` governs what may be said about work in progress).
