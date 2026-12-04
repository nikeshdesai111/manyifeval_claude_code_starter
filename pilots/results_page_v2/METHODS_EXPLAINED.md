# How every number on the K10 results page was made

A guide to every experiment, figure, panel, table, interval and test on the K10 results page (`pilots/results_page_v2/page/index.html`), written for the Tuesday slides. Status as of 2026-11-29, 23:55 ET (task decomposition included).

How to use it:
- **Part 1:** the data.
- **Part 2:** the predictors.
- **Part 3:** the statistical toolkit. Every test on the page is built from about ten tools, and each is explained once here.
- **Part 4:** the page section by section: what each figure or table shows, how it was computed, how to read it, and its caveats.
- **Part 5:** caveats you should know before presenting.
- **Part 6:** questions you are likely to get, with answers.
- **Part 7:** where everything lives in the repo.
- **Part 8:** methods added after 29 November (statistical review, awkwardness, task extras, truncation).

> **Status (updated 2026-12-02, page v43).** Parts 0–7 were written on 2026-11-29 for the slides and describe the page as it was then. Since then, a statistical review changed the page (build steps 1–14 in `BUILD.md`). This guide is updated as follows:
> - **Attention is removed everywhere** (owner decision, 2026-12-02). Comparisons in scope: #1 B1 → H1 and #2 B2 → H2 (primary), #5 B1 → B1+H and #6 B2 → B2+H (secondary).
> - **Part 8 (new)** explains every method added after 29 Nov, in the order of `CHANGES.md`.
> - **Superseded in Parts 3–4, kept as history:**
>   - The "correlation gain" and demean-then-correlate rows (3.11, and the "why" boxes in 4.5.6, 4.6.4, 4.7.3, 4.8.6) were replaced by the **encompassing regression** (8.1) and the **noise-corrected error cut** (8.6).
>   - Within-context permutation counts per type (3.7) no longer rank types; per-type claims use **jackknife-t + BH** (8.4).
>   - The strict-prefix load curve and its early / late slopes (4.6.1, 4.6.5) were replaced as the primary append measure by the **subset-append middle-slot shape test** (8.3).
>   - Relative companion pair effects (4.7.2) were replaced by the **additive companion model** (8.2).
>   - Position RMS uses the **ordering-corrected** estimator (8.0).
>   - Figure names and "red box" references point to the pre-v36 figures; the paper figures are in `paper_figures_v2/` (`figure_registry.py`).
> - **When this guide and another source disagree**, saved tables, frozen specs, `results/k10_paper/PAPER_LEDGER.md` and `placement_audit/PLACEMENT_AUDIT.md` win (the order in the research-writing skill).
>
> **Predictor labels:** the page uses the code's definitions: H1 = S + H and H2 = S + R + H (the hidden state *replaces* the prompt embedding); B1+H = S + P + H and B2+H = S + P + R + H *add* it.

---

## Part 0. The story in one paragraph

Three models (Llama-3.1-8B-Instruct, Gemma-2-2B-it, Gemma-2-9B-it) each answered prompts made of one task plus 1–10 automatically checkable formatting rules, 5 responses per prompt. Every rule in every response was checked by its official verifier. We then measured four effects, each on **matched prompt pairs that differ in exactly one thing**:

- **A. Position:** move the rule.
- **B. Increasing k:** add one more rule.
- **C. Companion:** swap one neighbouring rule.
- **D. Task:** same rules, different task.

All four effects are real in all three models. For each one we asked whether probes on the model's own pre-generation state (the hidden state H) predict the *change in risk* better than strong text-embedding baselines, and if so where and why. In short, the hidden-state probe (H2) beats the baseline (B2) on all four in every model:

- **Position:** the advantage is prompt-specific and survives controls for rule type and risk level.
- **Increasing k:** the advantage is modest and mostly about which type of rule is added.
- **Companion:** the advantage is concentrated in rule pairs that really interact.
- **Task:** the advantage is concentrated in task-sensitive rule types, survives controls for type, family and risk, and extends to the task × rule interaction.

---

## Part 0.5. Why we did not use the original ManyIFEval prompts as they are

The sources are `docs/audit_findings.md` (an audit of the pinned release, commit `5c1ba29`), `research_plan.md` and `docs/decision_tracker.md`.

### What the original release looks like

- 216 tasks. Each task has **one fixed list of 10 exact rules**, and its prompts are the **nested prefixes** of that list: k = 1..10, which is 2,160 prompts in total.
- Rule k is always added **at the end** of the k − 1 rules before it.
- Each task has its own exact rules (one instantiation of each type per task).
- The type list always follows one hidden pattern: 7 types are always present, plus one of {existence, frequency}, one of the 3 case types and one of the 3 length types. That gives 18 possible lists. The script that produced them is not released.

### The problems, and what we changed

| Problem in the original | Why it matters for us | What we did |
|---|---|---|
| **k, position and rule identity are confounded.** One fixed order per task, built by appending: the rule added at step k is always in slot k, and the 10th rule is always last. | When a rule fails more at higher k, you cannot tell whether that is because there are more rules, because it sits later in the list, or because of which rule it is. | **COA orderings:** each subset is shown in k(k−1) orders, so every rule sits in every slot and every ordered pair sits in every slot pair. Position is now separated from rule identity and from k (card A). |
| **One prompt per (task, k).** Only 216 prompts at each k, each a single list. | There are no matched pairs that differ in only one thing, and too few examples to train probes. | Chains × COA orders × 3 tasks: 375,000 TRAIN and 775,500 TEST prompts per model. |
| **Composition drifts with k.** A rule's companions are always the same earlier rules, in the same order. | You cannot change one neighbour while holding everything else fixed, so companion effects cannot be measured. | **Cyclic nested chains:** each rule starts one chain, so at every k each rule appears in exactly k of the subsets with different companions. TEST adds **every** subset. This creates strict append pairs (card B) and one-companion swaps (card C). |
| **Task and rules are confounded.** Each task has its own exact rules. | You cannot ask "same rules, different task: does the risk change?" | **Pools of 3 tasks share one rule pool**, and every configuration appears with all 3 tasks. The task comparison is exactly matched (card D). |
| **Parameters have an undocumented origin.** 92.3% of the arguments are draws from the IFEval code defaults; **7.7% (166) were copied from the original hand-written IFEval prompts**, which is where all **90 out-of-range values** come from (e.g. "at least 1,200 words", 5–20 placeholders, keyword lists of up to 12 words). | That distribution cannot be reproduced or described. | Every exact rule is drawn fresh from the **released code's default generators** (`build_description()` with no arguments), with fixed seeds. |
| **Unchecked contradictions and impossible rules.** The release has "fewer than 1 sentence" (tasks 201, 2825), which is impossible. Task 1381's rule set pairs a forbidden word with the same word as required, avoided only by chance. Compatibility follows the hidden pattern above, which disagrees with IFEval's own conflict list. | A violation label is meaningless if the rule set cannot be satisfied. | A documented compatibility rule, rejection of provable contradictions, and a **witness response that passes all 10 verifiers on every task** in each pool. So every prompt is satisfiable, and rejections are logged. |
| **One generated answer per prompt** (in typical use). | A single pass/fail cannot give a violation probability to predict or compare. | **5 responses per prompt per model.** We predict, and measure changes in, a violation *rate*. |
| **No held-out-task design for learning.** | Probes must be tested on tasks they never saw. | **Grouped split:** 50 TRAIN / 22 TEST pools, no shared tasks, with grouped CV inside TRAIN. |

What we kept: ManyIFEval's 15 rule types, their wording (our serializer reproduces all 2,160 released prompts byte for byte), its official verifiers, its 216 tasks, and k up to 10. No relevance filter: odd but possible pairings, such as a tweet with a word minimum, are kept, as in the original.

### Why per-rule-type probes (15 heads), not one head per exact rule or one shared head

- **Exact rules do not repeat.** Each pool draws its own exact rules, so most TEST exact rules never appear in TRAIN: of 103 TEST exact rules, only 25 also occur in TRAIN, and those are the parameter-free ones. A head per exact rule could not score a new rule, and it would have only one pool's data to learn from.
- **One shared head for all types is too coarse.** "No commas", "at least 300 words" and "wrap in quotation marks" fail for different reasons. A single linear mapping from hidden state to risk would have to serve all of them at once.
- **Per-type heads are the middle ground.** Every parameter variant of a type shares one head, giving thousands of training rows per type and **generalisation to new parameters**: "at least 4 'q's" is scored by the letter-frequency head even if TRAIN only saw other letters. The rule embedding R tells the head which variant it is facing.
- **Fair comparisons.** Since the 2026-11-20 amendment, **every** predictor (B1, B2, H1, H2, …) uses the same 15 per-type heads and the same structure block S. A probe-vs-baseline difference is therefore due to the features, not the model architecture.

---

## Part 0.6. Building the dataset step by step (slide walkthrough)

**Goal.** We want to measure four things separately: **position**, **number of rules (k)**, **companion rules** and **task**. In ordinary prompts they all change together. So we build the data so that, for each factor, there are pairs of prompts that differ in **only that factor**.

**Step 1. Start from ManyIFEval's 15 rule types.** Some types exclude each other (e.g. "all lowercase" vs "all capitals"). The largest set that can coexist is 10 types, so prompts go up to k = 10.
- *Ensures:* every prompt we build is a legal ManyIFEval combination.

**Step 2. Put the 216 tasks into 72 pools of 3**, each task from a different task family.
- *Ensures:* we can later show the same rules with 3 different tasks (the **task** comparison).

**Step 3. Give each pool one set of 10 exact rules**, one per compatible type. Parameters are drawn from ManyIFEval's own code, e.g. "use at least 3 placeholders". We check that one example response passes all 10 rules for each of the pool's tasks.
- *Ensures:*
  - the 3 tasks in a pool share **identical rules**;
  - **every prompt is satisfiable**, since one response passes every subset;
  - different pools have different parameter values, so results are not tied to one wording.

**Step 4. Choose which rule subsets to use: chains.** Shuffle the pool's 10 rules into a random order and call them A…J. Start a chain at each rule and walk around the circle:
- chain 1 = A, AB, ABC, …, ABCDEFGHI;
- chain 2 = B, BC, BCD, …;
- … through chain 10 = J, JA, JAB, …;
- plus the full set A…J at k = 10.

*Ensures:*
- **Balanced composition:** at every k, each rule appears in exactly k of the subsets, so the rule mix doesn't drift as k grows (unlike the original, where the 10th rule only appears at k = 10).
- **"Add one rule" pairs** (the **k** comparison): each subset is the previous one plus one rule, e.g. AB → ABC.
- **Varied companions** (the **companion** comparison): each rule appears alongside different neighbours, e.g. C with AB, with BD, with DE.

**Step 5. Choose the orders of each subset: balanced orderings (COA).** A subset of size k is shown in k(k−1) orders: 6 orders at k = 3, 90 at k = 10. These are picked so that every rule sits in every slot equally often, and every pair of rules occupies every pair of slots once.

*Ensures:*
- **Position is separated from rule identity:** e.g. A at the top in [A,B,C] vs A last in [B,C,A], with the same rules and task (the **position** comparison).
- **Companions can be swapped in place:** e.g. [A,B,C] vs [D,B,C]. Target C stays in slot 3 with B in slot 2, and only slot 1's neighbour changes.
- **Strict "append" pairs exist:** [A,B] → [A,B,C], where the old rules keep their slots and one rule is added at the end.
- **It's affordable:** k(k−1) orders instead of all k! (at k = 10 that is 90 instead of 3.6 million).

At k = 6 and k = 10 a perfect design of this size cannot exist mathematically, so we use stacked Williams squares. Every rule is still in every slot equally often, and every pair is still neighbours equally often; only the any-two-slots pair balance is approximate.

**Step 6. Attach every ordered list to all 3 tasks of the pool.**
- *Ensures:* the same exact ordered rules appear under 3 tasks (**task** pairs).
- Per pool: 2,500 ordered lists × 3 tasks = 7,500 prompts.

**Step 7 (test only). Add every possible subset.** Chains only put nearby rules together at small k. Test pools therefore get all 1,023 subsets of the 10 rules, each in 2k balanced orders (every rule twice in every slot).
- *Ensures:* every pair of rules co-occurs at every k, giving many more companion and add-one-rule comparisons.

**Step 8. Generate and check.** Each model writes 5 responses per prompt, and every rule in every response is checked by ManyIFEval's official verifier.
- *Ensures:* each rule in each prompt gets a **violation rate**, not a single yes/no.

**Step 9. Split by pool.** 50 pools for training, 22 for test (375,000 and 775,500 prompts per model). No task appears in both splits.
- *Ensures:* probes are scored on **tasks they never saw**.

### How each factor is then isolated

| Factor | Compare | Held fixed |
|---|---|---|
| A Position | same rule in different slots, e.g. [A,B,C] vs [B,C,A] | task, rule set |
| B Number of rules | before vs after adding one rule at the end, e.g. [A,B] → [A,B,C] | task, existing rules and their slots |
| C Companion | one neighbour swapped, e.g. [A,B,C] vs [D,B,C] | task, k, target and its slot, all other slots |
| D Task | same ordered list under another task | every rule and every slot |

---

## Part 1. The data

### 1.1 Ingredients

- **Rule types (15).** These are ManyIFEval's instruction types with official verifiers, e.g. `startend:quotation`, `detectable_format:title`, `punctuation:no_comma`, `keywords:letter_frequency`, `length_constraints:number_sentences`.
  - Five are "fixed" (no parameters): english capital, english lowercase, title, no comma, quotation. On the figures they sit above a black line.
  - The other ten are "parameterised", e.g. "at least 3 placeholders".
  - Some types exclude each other:
    - keywords: existence / frequency
    - case: capital / lowercase / capital word frequency
    - length: words / sentences / paragraphs

    The largest compatible set is 7 universal types + 1 from each exclusive set = **10 rules**. That is why k stops at 10.
- **Exact rule.** A type plus its parameters, e.g. "use the letter 'q' at least 4 times". There are 291 distinct exact rules: 213 in TRAIN, 103 in TEST, 25 in both (the parameter-free ones).
- **Tasks (216).** These are ManyIFEval's task texts, in **72 groups ("pools") of 3 tasks**. Each pool's 3 tasks come from three different task families (a proposed taxonomy, not official labels).
- **Rule pool.** Each pool has one fixed set of **10 exact rules**, shared by its 3 tasks. A constructed witness response passes all 10 verifiers on each task, so every prompt is satisfiable.

### 1.2 Prompts

The prompt text is:

```
<task text>

Your response should follow the instructions below:
- <rule 1>
...
- <rule k>
```

Slots (positions) are numbered 1..k from the top.

**Which subsets.** Each pool's 10 rules are put in a random chain order A..J.
- Chains 1–10 walk around that order cyclically. Their nested prefixes give subsets of size k = 1..9.
- Chain 0 is the full pool, k = 10.
- At every k, each rule appears in exactly k of the 10 subsets, so rule composition does not drift with k.

**Which orders.** Each subset is shown in **k(k−1) orders** from a strength-two component orthogonal array (COA): every ordered pair of rules occupies every ordered pair of slots exactly once.
- That gives 1, 2, 6, 12, 20, 30, 42, 56, 72 and 90 orders for k = 1..10.
- At k = 6 and 10 an exact COA cannot exist, so stacked **Williams squares** are used. These are still exactly position-balanced (every rule in every slot equally often) and neighbour-balanced, but only approximately pairwise-balanced.

**TEST expansion.** TEST also contains **every other subset** of each pool (all 1,023 non-empty subsets). Each added subset is shown in 2k Williams orders, so every rule sits twice in every slot.

**Configuration.** One ordered rule list. Every configuration in a pool appears with **all 3 of the pool's tasks**. This is what makes the task comparison (card D) clean.

### 1.3 Split, scale and responses

| | TRAIN | TEST |
|---|---|---|
| Pools (groups) | 50 | 22 |
| Tasks | 150 | 66 |
| Prompts per model | 375,000 | 775,500 (165,000 chain + 610,500 expansion) |
| Prompt–rule rows per model | 2,746,500 | 4,526,940 |

- **Split.** Split S3, a fixed grouped split: no task appears in both.
- **TRAIN CV.** TRAIN is divided into 5 cross-validation folds of 10 pools each.
- **Responses.** 5 per prompt per model, sampled. A rule's **observed violation rate** in a prompt is p = v/n, with v violations out of n = 5 responses.
- **When TEST was opened.** On 2026-11-27, under a frozen, hashed pre-specification (`results/k10_paper/prespec/K10_TEST_PRESPEC.md`). Gemma-9B was added via a hashed addendum.

### 1.4 Why the pool is the unit of everything

The 3 tasks of a pool share the same 10 exact rules, and everything inside a pool is correlated. Pools are what was randomly split into TRAIN and TEST. So **every interval and every test on the page treats the pool as the independent unit** (22 on TEST, 50 on TRAIN), never the individual prompt or response. This is conservative: with millions of responses, treating prompts as independent would give intervals that are far too narrow.

---

## Part 2. The predictors (what is being compared)

### 2.1 Feature blocks

| Letter | What it is |
|---|---|
| **S** | Structure: k, the target's slot, one-hot companion types (15), prompt length in tokens, the target rule's span length, and its distance to the final prompt token. Every predictor has S. |
| **P** | Prompt embedding: frozen BGE-M3 text encoder applied to the whole prompt. |
| **R** | Rule embedding: frozen BGE-M3 embedding of the exact target rule's text. |
| **H** | Hidden state: the generator's own hidden state at the **final prompt token**, before it writes anything, at one layer chosen by cross-validation. Candidate layers: Llama 8/12/16/24/33, Gemma-2B 7/10/13/20/27, Gemma-9B 11/16/21/32/43. |
| ~~A~~ | *Removed 2026-12-02 (owner decision): attention to the rule's tokens. Still computed on disk, never reported.* |

### 2.2 Predictors (correct definitions, from the code)

| Name | Blocks | Plain meaning |
|---|---|---|
| Structure only | S | reference |
| **B1** | S + P | text baseline, prompt only |
| **B2** | S + P + R | text baseline, prompt + rule (**the main baseline**) |
| **H1** | S + H | hidden state instead of the prompt embedding |
| **H2** | S + R + H | hidden state + rule embedding (**the main probe**) |
| B1+H | S + P + H | text + hidden state |
| B2+H | S + P + R + H | text + rule + hidden state |

**Model form.** For each predictor and model there are 15 ridge-penalised logistic regressions, one per rule type. Each outputs a predicted probability q that the rule is violated in that prompt.

**Fitting.**
- The penalty strength (and, for H, the layer) is chosen by grouped 5-fold CV on the 50 TRAIN pools, minimising held-out log loss.
- The chosen settings are refitted once on all of TRAIN, saved and hashed, then applied **unchanged** to TEST.
- On TRAIN, the analyses use **out-of-fold** predictions: each pool's predictions come from a model that never saw that pool.

### 2.3 The comparisons

| # | Comparator → candidate | Question |
|---|---|---|
| 1 | B1 → H1 | does the hidden state beat the prompt text embedding? |
| **2** | **B2 → H2** | **same, with the rule embedding on both sides (primary)** |
| 5 | B1 → B1+H | does adding H to text help? |
| 6 | B2 → B2+H | same with the rule embedding |

#1 and #2 are primary, #5 and #6 secondary (#3, #4, #7 and #8 used attention and were removed on 2026-12-02; the numbering is kept so labels match the code and earlier files). **Positive always favours the candidate** (the right-hand predictor). On the page, green means the candidate is significantly better and red means significantly worse.

---

## Part 3. The statistical toolkit

### 3.1 Units

- Rates are probabilities of violating a rule, shown in **percentage points (pts)**. "+2 pts" means, e.g., 20% → 22%.
- Δ-MSE is shown **×10⁻³** in probability² units (see 3.10).
- Correlations are plain Pearson r.

### 3.2 Matched contrasts

Each effect is measured by comparing **the same exact rule** in two prompts that differ in exactly one controlled way. The matches were built from prompt metadata (`src/mife/k10paper/ev/matches.py`) **before any outcome was read**.

| Card | Match | What is held fixed | What differs |
|---|---|---|---|
| A Position | position cells/pairs | pool, task, exact rule subset, target rule | the target's slot |
| B Increasing k | strict append pairs | pool, task, the first k rules in order | one rule appended at slot k+1 |
| C Companion | C2 swaps / C1 contexts | pool, task, k, target and its slot, all other slots | the rule in one other slot |
| D Task | task pairs | pool, exact ordered configuration, target rule | the task text |

**Position slot risk.** Under balanced orders, each slot has several prompts that put the target there. The slot's risk is the target's rate averaged over those prompts, each weighted 1/(number of orders for that slot). Because the orders are balanced, where the *other* rules sit averages out.

### 3.3 Hierarchical equal weighting (`stats.group_table`)

Every Evaluation 2 style estimate is a weighted mean. The weights split equally at each level of a hierarchy:

**stratum (k or transition) → pool → task → context → comparison.**

Concretely:
1. Average comparisons within each context.
2. Average contexts within each task.
3. Average tasks within each pool. This gives one number per (stratum, pool).
4. Average over pools for each stratum.
5. For a single headline number, average over strata ("equal-k macro").

**Why:**
- High-k strata have vastly more pairs (k = 10 has 90 orders per subset), so without this the headline would be dominated by large k.
- Pools must count equally, because they are the independent unit.

### 3.4 Confidence intervals: the paired pool bootstrap (`stats.Boot`)

**The idea:** if we could rerun the study on a new set of pools, how much would the number move?

**Procedure** (B = 10,000 replicates, fixed seed 20261203):
1. Draw 22 pools **with replacement** from the 22 TEST pools (50 from 50 on TRAIN). A pool can appear 0, 1, 2 … times; this is stored as a vector of counts.
2. Recompute the estimate with each pool weighted by its count, keeping the hierarchy of 3.3 below the pool.
3. Repeat 10,000 times. The **95% interval** is the 2.5th and 97.5th percentiles of the 10,000 values (a percentile interval).

**Paired** means that within a model, every predictor, subset and quantity uses **the same 10,000 draws**. A difference such as "H2's error minus B2's error" is computed inside each replicate, so the interval of the difference correctly accounts for the two errors being correlated.

**Reading the interval:**
- If the interval excludes 0, the effect is called significant at about the 5% level.
- Intervals are **pointwise and unadjusted**: each one is a 95% interval on its own, with no correction for having many of them on the page. Where we needed a formal multiple-testing correction, we used a separate test (3.6–3.8).

**Leave-one-pool-out / t(21) jackknife.** Evaluation 1 also computes these as a sensitivity check (frozen prespec). They are not shown on the page.

### 3.5 Bootstrap p-values (for slopes)

For a slope (card B), the slope is computed inside each of the 10,000 replicates. The two-sided p-value is

**p = 2 × min(fraction of replicates ≤ 0, fraction ≥ 0)**, floored at 1/10,000.

This is approximate. It is less strict than a permutation test but standard.

### 3.6 Sign-flip permutation test on pools (`sigtests.signflip`)

This is the strictest, assumption-light test, used for the headline position result and the companion pair list.

1. Turn each pool into **one number** v_g, e.g. that pool's last − middle averaged over k.
2. **Null hypothesis:** no effect. Then each pool's value is as likely to be +v as −v (symmetric around zero).
3. Flip the signs of the pool values at random **100,000 times** and compute the mean each time. This is the null distribution.
4. **p = (1 + #{|null mean| ≥ |observed mean|}) / 100,001.** Two-sided. The smallest reportable p is about 0.00001, shown as "p < 0.001".

**Why it is good:**
- It needs no normality assumption.
- It uses the pool as the unit.
- It is easy to explain: "if position did not matter, positive and negative pools would be equally likely; we see 20 of 22 positive".

### 3.7 Within-context permutation tests (is a per-type effect real?)

These answer: for this rule type, does the factor change risk at all, more than sampling noise would?

**Position (slot shuffle, `position2.perm_test`):**
- Within each context, the slot labels are shuffled among the context's prompts (keeping each prompt's observed rate).
- **Statistic:** the variance of the k slot means within a context, averaged over contexts.
- 1,000 shuffles, seed 20261128.
- p = (1 + #{null ≥ observed}) / 1,001, so the minimum is **0.001**.

**Companion and task (response-level, `perm_type` in the two decomposition scripts).** This is stricter.
- Within each context (C1: the same background with different companions; task: the same pool, configuration and rule under its 3 tasks), the **individual responses** are reshuffled among the prompts.
- Technically, the context's pooled violations are re-dealt to its prompts by a multivariate hypergeometric draw, keeping each prompt's n.
- **Null:** the companion (or task) is irrelevant, so responses are exchangeable.
- **Statistic:** the variance of the target's rate across the context's prompts, averaged over contexts.
- 1,000 draws, seed 20261129, so the minimum p is **0.001**.
- This includes binomial noise exactly, with no approximation.

### 3.8 Multiple-testing corrections

**Holm** (controls the chance of *any* false positive; strict):
1. Sort the m p-values from smallest to largest.
2. Multiply the i-th smallest by (m − i + 1).
3. Take a running maximum and cap at 1.

Used for the pooled position contrasts, across models.

**Benjamini–Hochberg, BH** (controls the expected *share* of false positives among the discoveries; the standard choice for many tests):
1. Sort the p-values.
2. q_i = p_(i) × m / i.
3. Take a running minimum from the top and cap at 1.

Used for:
- the 45 per-type position tests (15 types × 3 models);
- the 45 per-type companion tests;
- the companion pair lists, within each model.

A result is significant if **q < 0.05**.

### 3.9 Noise-adjusted RMS (how big is an effect?)

This is the "How big" column of the verdict and the x-axis of the sensitivity panels.

**The problem.** With only 5 responses per prompt, an observed difference d = p_b − p_a between two matched prompts contains sampling noise even if the true effect is zero. Averaging d² would therefore overstate every effect.

**The fix.**
1. E[d²] = (true difference)² + Var(p_a) + Var(p_b).
2. An unbiased estimate of Var(p) for a binomial rate is **p(1 − p)/(n − 1)**.
3. So **csq = d² − V̂** (with V̂ the sum of the two variance estimates) is unbiased for the squared true effect.
4. For position, the slot risks are weighted averages of several prompts, so V̂ = Σ a²·Var.

**Aggregation:**
1. Average csq with the hierarchy of 3.3 (within type, equal per k).
2. RMS = 100 × √max(average csq, 0), in pts.
3. The square root is taken **once at the end**, not per pair.

The RMS is the typical size of the true change in risk for that factor and rule type, **regardless of direction**. A rule that is +20 in some contexts and −20 in others has RMS ≈ 20 even though its average is 0.

**Interval.** The bootstrap interval of the averaged csq, with each end square-rooted (clipped at 0).

**"Significant" by the bootstrap.** The interval of the averaged csq is above 0. This was used on older versions of cards C and D; both now use the exact permutation test.

**Verdict "How big".** The median over the 15 types of each model's RMS. On 22 pools, an RMS of about 1–2 pts cannot be told from zero.

### 3.10 Δ-MSE skill (does a predictor forecast the *change*?)

For every matched contrast:
- the **observed change** is dobs = p_b − p_a;
- each predictor's **predicted change** is d = q_b − q_a.

1. Squared error per contrast: (d − dobs)².
2. Average it with the hierarchy of 3.3. This gives each predictor's MSE.
3. **Δ-MSE = MSE(comparator) − MSE(candidate)**, reported ×10⁻³. Positive means the candidate's predicted changes are closer to the observed ones.

**Why no noise correction is needed.**
- dobs contains binomial noise, which adds the same expected amount, Var(noise), to *both* predictors' MSE.
- This is because the predictions were made without seeing those responses: TEST uses frozen refits, and TRAIN uses out-of-fold predictions.
- So the noise cancels in the *difference*. Absolute MSEs are inflated by noise, but Δ-MSE is not biased.

**% error reduction** (the "error cut" rows) = Δ-MSE / MSE(comparator) × 100. It is computed per stratum (k or transition), then averaged over strata. It answers "by what % does the probe shrink the baseline's error?". Because noise inflates the denominator, these percentages are **conservative**: the share of the *true*, noise-free error removed is larger.

### 3.11 "Beyond the easy stuff": demeaning and the correlation gain

Used in every "why do probes win" box.

**The question.** A probe can look better simply because it knows easy things, e.g. "quotation rules shift a lot at the last slot" or "risky rules move more". Does it still win after we remove that?

**Demeaning.**
1. Group the contrasts into cells, e.g. (rule type, k, slot i, slot j).
2. In each cell, subtract the **cell's mean** from the observed shift, and separately from each predictor's own predicted shift.
3. What remains is the *context-specific* part: how this particular prompt deviates from what is typical for its cell.
4. The cell means are computed **once on the whole split**, not re-estimated inside bootstrap replicates.

**Versions** (names on the page):

| Version | Groups the averages are removed within |
|---|---|
| `type` | rule type × k × slot pair (or the analogous strata in B, C, D) |
| `type_risk` | the above × a **risk decile**: the context's average observed rate, cut into 10 bins over the split; ties at 0 merged, so the page says "6–8 bins", "4–5 bins" etc. |
| `type_added_risk` (B) | the above × the type of the appended rule |
| `type_swap`, `type_swap_risk` (C) | × the two companion types swapped (and risk) |

**Metrics on demeaned values:**
- Δ-MSE and % error reduction, as in 3.10.
- **Correlation** between predicted and observed demeaned shifts, for the candidate and for the comparator, computed **per k** from the hierarchical weighted moments (r = cov / √(var·var)), then averaged over k.
- **Correlation gain** = r(candidate) − r(comparator), with its bootstrap interval from the same replicates.

**Reading it:**
- Correlation measures whether the predictor gets the **direction and ranking** right (which prompts shift more or less than usual), regardless of scale.
- Δ-MSE measures whether it gets the **sizes** right.
- A predictor can rank better while misjudging sizes. That is the "correlation gain above 0, error cut slightly below 0" pattern seen under the strictest controls in B and C.
- Absolute correlations are low partly because dobs is noisy (5 responses). Noise attenuates both predictors equally, so the *gain* is still a fair comparison.

**Risk-decile caveat.** Ten bins leave some risk variation inside each bin. A synthetic check (test data only) showed that a probe which knew *only* risk levels kept about half its correlation gain after this control. So a gain that does **not drop** under the risk control (position) is strong evidence of information beyond risk.

### 3.12 Evaluation 1 metrics (who will break which rule)

Each response × rule check is one binary outcome.

| Metric | Definition | Better is |
|---|---|---|
| **NLL** (primary) | mean negative log-likelihood per outcome, −[v log q + (n−v) log(1−q)] / Σn, with q clipped to [10⁻⁶, 1−10⁻⁶] | lower |
| **AUROC** | the probability that a random violated check gets a higher predicted risk than a random compliant check, over all outcomes pooled (ties count ½) | higher |
| Brier | mean squared error of q against the binary outcome | lower |
| ECE | calibration error over 10 bins set at the deciles of TRAIN out-of-fold predictions | lower |

- **NLL reduction** = NLL(comparator) − NLL(candidate); **AUROC gain** = AUROC(candidate) − AUROC(comparator). Both come with 22-pool paired bootstrap intervals.
- **"x/15 types"** = the number of rule types on which the candidate has lower NLL.

### 3.13 Status labels: frozen vs exploratory, train vs test

**Frozen** (decided before TEST was opened, hashed):
- Evaluation 1;
- the Evaluation 2 Δ-MSE table;
- the RMS, signed effects and per-type position permutation test that come from the Evaluation 2 code.

**Exploratory** (decided after TEST was seen):
- the last − middle test;
- every "where/why" box;
- the append decomposition and the subset append;
- the companion and task decompositions.

**Protections for the exploratory work:**
1. Each analysis got its own pre-specification, written and **sha256-hashed before it was run** (`pilots/results_page_v2/PRESPEC_*.md`). Each is logged with its date in `results/k10_paper/prespec/CHANGES.md`.
2. Each was **run on TRAIN first, then TEST, with no change in between**. TRAIN (50 pools) never informed the original TEST choices and has more data. When TRAIN agrees, the finding was not cherry-picked from TEST.
3. A claim is called **general only if it holds in all three models**.

---

## Part 4. The page, section by section

### 4.1 Header numbers (16% → 30% …)

**Source:** `failure_by_k.csv`, TEST.

**Per-rule violation rate at k:**
1. For each (k, pool, exact rule), take the mean of p over prompts.
2. Average over rules within each pool.
3. Average over pools, equal weight.

**"Responses that follow every rule":**
1. A response is "all followed" if it has zero violations.
2. Take the share of all-followed responses per prompt.
3. Average over prompts within each pool, then over pools.

The k = 1 and k = 10 values are the headline. On TEST every rule appears at every k, so the curve compares the same rules surrounded by more of them.

### 4.2 Verdict table (A–D)

- **"How big":** the median over the 15 types of the noise-adjusted RMS (3.9), Llama / Gemma-2B / Gemma-9B.
- **"Which rules":** per-type details.
- **Position row:**
  - the pooled last − middle results (4.5.1);
  - per-type permutation counts (13 / 13 / 11 of 15);
  - signed last − first examples from the Evaluation 2 position heatmaps.
- **Increasing k row:** the card B findings.

The RMS sizes are much larger than the average effects (e.g. position RMS 8–13 pts vs last − middle 1–2 pts). This is because RMS counts movement in both directions per rule type and context, while the average lets opposite directions cancel.

### 4.3 "The failure: more rules, more violations" (figure f0 + tables)

**Panels:**
- **A:** per-rule violation rate by k.
- **B:** share of responses that follow every rule, by k.
- **C:** each rule type alone (k = 1, open dot) vs among 10 (k = 10, filled).
- Bands and intervals are 95% pool-bootstrap.

**Table.** Exact values with intervals. The rule-by-rule table is panel C in numbers.

**Takeaway:**
- Responses that follow every rule collapse from 74–87% to 0.1–4%.
- Per-rule violation roughly doubles.
- A few types are *lower* at k = 10 than alone (listed under the table). So "more rules, more risk" is not a full description, and a per-rule forecast is needed.

### 4.4 "Why predict violations before generating"

This is motivation text, with no statistics: verifying after generation is costly, and knowing in advance would allow reordering, splitting, routing or targeted checking.

### 4.5 Card A: Position

#### 4.5.1 Slot curves figure (red box, top) and the last − middle table

**Figure (`A_slot_curves`)**, from the Evaluation 2 position code:
- For each k (2–10) and slot j, the mean slot risk over contexts (hierarchy of 3.3), with 95% pool-bootstrap bands.
- Each panel's footnote shows last − first.

**Main test, last − middle.**
- **Definitions,** for a context with k ≥ 3:
  - last = slot k;
  - middle = the average of slots 2 … k−1;
  - first = slot 1.
- **Contrast:** last − middle, per context. It is averaged by the hierarchy within each k, then equally over k = 3..10.
- **Interval:** 22-pool bootstrap.
- **p-value:** the sign-flip test (3.6) on the 22 pool values (each pool's contrast averaged over k), Holm-adjusted across the 3 models within each contrast.
- **"20/22 pools > 0":** the count of pools with a positive value.
- **Script:** `sig_last_mid.py`.

**Results:**

| | Llama | Gemma-2B | Gemma-9B |
|---|---|---|---|
| TEST, pts | +1.71 [+1.18, +2.22] | +2.07 [+1.52, +2.61] | +1.30 [+0.64, +1.97] |
| TEST, p | < 0.001 | < 0.001 | 0.001 |
| TRAIN, pts | +1.23 | +1.93 | +0.70 |
| TRAIN, p | < 0.001 | < 0.001 | < 0.001 |

- **first − middle** is model-specific: positive for Llama and Gemma-9B, slightly negative for Gemma-2B (TEST −0.77, p = 0.025; TRAIN n.s.).
- **"24 of 24 intervals above zero; after Holm across all 24, largest p = 0.021":**
  - the per-k intervals (8 k values × 3 models) all exclude 0;
  - for the Holm step, each per-k p was **approximated** from its bootstrap interval with a normal approximation (SE = interval width / 3.92, z = estimate / SE), then Holm-adjusted over the 24.
  - This is a supporting check, not the main test.
- **Why "middle" and not "all others":** "all others" includes slot 1, which has its own model-specific effect. Middle isolates the last-slot effect from the first-slot effect.
- **Caveat:** this contrast was chosen after TEST was seen. That is why the TRAIN run, which agrees, matters.

#### 4.5.2 "Is last − middle driven by a few rule types?" (heatmap `A_last_mid_type_k_heat` + text)

**Heatmap:**
- Rows: rule type. Columns: k = 3..10, plus the mean over k.
- Cells: last − middle (pts) for that type and k, with a pool-bootstrap interval.
- **Bold** means the interval excludes 0. Colours are clipped at ±15 pts.

**Classification** (`A_last_mid_by_type_summary.csv`):
- "riskier last" = significantly positive at ≥ 5 of the 8 k values;
- "safer last" = significantly negative at ≥ 5 of 8.

Counts of "riskier last" types: 9 / 8 / 8 of 15.

**Robustness:**
- With an equal-weight mean over types, the effect stays positive after dropping the largest type (capital word frequency): +1.4 / +2.3 / +1.4.
- It also stays positive after dropping the two largest: +0.9 / +1.4 / +0.8.

**Takeaway:** the effect is broad, not a single type, even though quotation (both Gemmas) and title (Llama) go strongly the other way.

#### 4.5.3 Ends − middle figure (`A_pos2_ends`) and the by-k tables

- **Panel A:** ends − middle by k for each model, where ends − middle = mean(first, last) − middle.
- **Panels B–D:** first − middle (dashed) and last − middle (solid), per model.
- **"k values with interval above 0" table:** the count over k, per contrast and model.
- **Per-model tables:** four contrasts by k:
  - last − middle;
  - ends − middle;
  - last − all others (mean of every non-last slot, k ≥ 2);
  - last − second-to-last (slot k − slot k−1, k ≥ 2).

**"Other end contrasts" table.** The same pooled sign-flip test for the three other contrasts (`sigtests.position`; Holm across all contrasts × models). All three are significant, but each mixes in something model-specific:
- ends − middle includes the first slot;
- last − all others counts the risky first slot among the "others";
- last − second-to-last is inflated by a dip just before the last slot (e.g. Gemma-9B at k = 10).

#### 4.5.4 "Which rule types does position move?" (red box: `A_position_sensitivity_sig` + table)

**Dots:**
- The x-axis is the **noise-adjusted RMS** (3.9) of the position change over **all slot pairs** within a context, per rule type, with its 95% interval.
- This is a size measure regardless of direction.

**Filled vs open:** filled = the slot-shuffle permutation test (3.7) gives BH q < 0.05 across the 45 type × model tests.

**Table:** RMS, permutation p and BH q per type and model.

**Result:** significant for 13 / 13 / 11 of 15 types. The non-significant ones are things like letter frequency and forbidden words, which a model gets right or wrong regardless of position.

**Note on number words (Gemma-2B):** RMS 9.6 but p = 1.000. The RMS interval can be wide and the bootstrap size measure can be positive while the permutation test finds no slot structure. Trust the permutation test for "is there an effect".

#### 4.5.5 "Do the probes predict the last-slot shift better than the baselines?" (table)

**Script:** `last_slot_shift.py`. **Spec:** `PRESPEC_last_slot_shift.md`.

**Quantity,** per context (k ≥ 3): shift = risk with the target last − mean risk in slots 2..k−1.
- Observed: from the rates.
- Predicted: the same formula applied to each predictor's q.

**Score:** Δ-MSE ×10⁻³ (3.10), equal per k, then pool, task and context, with bootstrap intervals. TEST uses the frozen refits; TRAIN uses out-of-fold predictions.

**Rule (fixed in advance):** a comparison counts as a win if its interval is above 0.

**Result:**
- **#2 B2 → H2** wins in all three models on TEST and TRAIN; so does #6.
- No comparison flips sign between TRAIN and TEST.

#### 4.5.6 "Why do probes beat baselines on position?" (red box, two tables)

**Scripts:** `position_decomposition.py` and `position_risk_control.py`. **Data:** all Evaluation 2 position slot pairs (i < j) with k ≥ 3. Pair shift = risk at slot j − risk at slot i.

**(a) Where: last slot or not?**
- % error reduction (H2 vs B2) on pairs that involve the last slot (j = k) vs pairs that don't (j < k).
- **Result:** about equal (~9–12% each).
- **Meaning:** the probe's position advantage is **not** about the last slot specifically. It is general across slot pairs.

**(b) Direction beyond rule type.**
- Shifts are demeaned within (rule type, k, i, j). The correlation gain is computed as in 3.11.
- **Result:** +0.12 / +0.17 / +0.12, all above 0, TRAIN the same.

**(b) Risk control.**
- The analysis is repeated with demeaning also within deciles of the context's average observed risk.
- **Result:** the gain *stays or grows*: +0.17 / +0.17 / +0.15.
- The **baseline's** own correlation collapses: 0.27 → 0.03, 0.20 → 0.09, 0.27 → 0.12.
- The probe keeps 0.20 / 0.26 / 0.27.

**Reading:**
- The baseline's apparent knowledge of position was mostly "how risky is this rule here".
- The hidden state carries information about how *this specific rule in this specific prompt* reacts to where it is placed, beyond its type and its risk level.

**An example for the slides:**
- Two prompts both contain a quotation rule with about 30% risk.
- In one, moving the rule to the end raises its risk by 8 pts; in the other, by 1 pt.
- After removing the type average and the risk-level average, the baseline cannot tell these two apart (r ≈ 0.03). The probe ranks them correctly more often (r ≈ 0.20).

### 4.6 Card B: Increasing k (append)

**The match.** A strict prefix pair: a prompt with k rules, and the prompt whose first k rules are exactly those, in the same order, plus one new rule at slot k+1.
- Scored: the change in risk of each **retained** rule (after − before). The appended rule itself is not scored.

**Why only 1→2 … 8→9 exist.**
- **9 → 10:** the k = 10 orders (Williams squares) never start with a k = 9 order, so this step cannot be measured.
- **TRAIN 5 → 6 and 6 → 7:** the k = 6 orders likewise never extend k = 5 orders, and no k = 7 order extends a k = 6 order.
- The subset-append check (below) covers these steps.

**The artifact we found.**
- The retained rule that was in **slot k** (the "former last") moves from last to second-to-last when a rule is appended. It therefore *loses* the last-slot penalty from card A.
- Its share of the retained rules is 1/k: all of them at 1 → 2, half at 2 → 3, and so on.
- So averaging over all retained rules makes even a **constant** load effect look like "rise, then plateau".
- The fix is to split the retained rules into **former_last** and **rest** (slots < k).

#### 4.6.1 Load curve figure (red box, `B_load_curve`) and slope table

**Curves:**
- solid: **rest** (the clean load curve);
- dashed orange: former_last;
- dotted grey: all retained rules (the original curve).

Each point is the mean change per transition (equal per pool, task and prompt pair; retained rules equal within a pair), with 95% pool-bootstrap bands.

**Main finding:** all 21 of 21 step × model intervals for "rest" are above 0. Adding a rule raises the others' risk at every step, in every model.

**Slopes table:**
- OLS slope of the per-step effect against the step number, computed inside every bootstrap replicate, with bootstrap p-values (3.5).
- **Windows:**
  - overall: 2→3 … 8→9;
  - early: 2→3 … 5→6;
  - late: 5→6 … 8→9;
  - early − late: the levelling-off test.
- **Interpretation rule** (fixed in advance):
  - overall slope > 0 means the cost per added rule grows;
  - ≈ 0 means a constant cost;
  - "rise then plateau" needs early > 0, late ≈ 0 and early − late > 0.

**Results:**

| Model | Cost per added rule | Slope | Shape |
|---|---|---|---|
| Llama | grows from +0.8 to +2.4 pts | +0.26/step, p < 0.001; TRAIN +0.18 | growing |
| Gemma-2B | about +2.8 pts | late slope −0.22, p = 0.001 | flat, then a slight decline |
| Gemma-9B | about +1.9 pts | −0.01, p = 0.805 | constant |

There is **no general "rise, then level off"**.

**Gemma-9B early − late caveat.** This is "significant" (+0.16, p = 0.005), but neither the early nor the late slope is significant on its own, so it does not meet the plateau rule.

#### 4.6.2 Second measure: subset append (`B_subset_curve` + slope table)

**Script:** `subset_append.py`. **Status:** a robustness check.

**Method:**
1. Compare whole rule **sets**: S vs S ∪ {one more rule}, in the same pool and task. This works for any S, not just prefixes, so every step 3 → 4 … 9 → 10 exists in both splits.
2. A rule's set-level risk is averaged over **only the orders that put it in a middle slot** (2..k−1), in both sets. Because the orders are balanced, no end effect enters ("middle_slots", the primary version).
3. An "all_slots" version exists in the tables. It has a small artificial early rise, because end effects are diluted by 1/k.

**Result:**
- 42 of 42 step × model × split intervals are above 0.
- The shapes match the strict curve: Llama grows (slope +0.20 TEST, +0.17 TRAIN); Gemma-2B shrinks (−0.14, −0.25); Gemma-9B is constant on TEST (−0.05, n.s.) and declines slightly on TRAIN (−0.13).

#### 4.6.3 Per-step table and "The rule that was last"

- **Per step:** the "rest" values with intervals.
- **Former last:**
  - Llama ≈ 0 at every step;
  - Gemma-2B goes from +0.6 down to −0.9;
  - Gemma-9B gets significantly **safer** from 5→6 to 7→8 (down to −1.6).
- Losing the last-slot penalty cancels or outweighs the extra load.

#### 4.6.4 "Where and why do probes beat baselines on append?" (red box)

**Script:** `append_decomposition.py`.

**(a) Where:** % error reduction for H2 vs B2:
- on rest: 4.5 / 2.6 / 6.1%;
- on the former-last rule: similar;
- on early vs late steps: similar.

Everywhere, but smaller than for position (9–12%).

**(b) Beyond type, step, slot and risk:** the correlation gain is +0.05 / +0.03 / +0.07, all above 0 and the same on TRAIN. But the baseline keeps a lot of correlation here (0.29 / 0.25 / 0.28): text already reveals much about which rules an append will hurt.

**(c) Also holding the appended rule's type fixed:**
- both correlations fall to near 0;
- the probe keeps a small ranking edge (+0.06 / +0.07 / +0.07);
- but its squared error is slightly worse than the baseline's (−0.7 / −1.2 / −1.4%).

**Reading:** how much an added rule hurts the others depends mostly on *what kind of rule is added to what kind of rule*. The probe's advantage here is real but modest.

#### 4.6.5 Appendix: the original curve and the old shape test

- **Curve:** all retained rules, per transition.
- **Old shape test** (`sigtests.append_shape`): early slope over 1→2…4→5 and late slope over 4→5…8→9.
- Its "rise then plateau" for Gemma-2B is explained by the former-last mix, not by load.

### 4.7 Card C: Companion

**C2 swaps (strict pairs).** Two prompts with the same pool, task, k and target in the same slot, and all other slots equal **except one**, which holds a different companion. Scored: the target's change in risk.

**C1 contexts.** Fix everything except the companion at one slot. Collect all prompts that fill that slot with different companions: a "context" with 2+ alternatives.

#### 4.7.1 Sensitivity panel (`C_companion_sensitivity_sig`)

- **x-axis:** noise-adjusted RMS (3.9) of the target's change over C2 swaps, per type.
- **Filled:** the **response-level permutation test** (3.7) on C1 contexts, BH q < 0.05 across 15 × 3.
- **Result:** every type is significant in every model, on TEST (all p = 0.001, the minimum possible) and on TRAIN.
- **Size:** RMS median 14 / 18 / 14 pts.

#### 4.7.2 "Which companion pairs matter in every model?" (table)

**Effect per (target type, companion type)**, called dsig:
- In each C1 context: the target's rate with this companion minus the mean rate with the *other* companions in that context.
- Averaged over contexts and tasks within each pool, then over pools.

**Exact test:**
- the sign-flip test (3.6) on the pool values;
- BH within each model over the 158 pairs with ≥ 5 pools.

**Significant pairs:** 39 / 36 / 17. **6 pairs are significant in all three models with the same sign**; 5 of them are also on the TRAIN all-three list (12 pairs on TRAIN).

**Largest:** a title rule makes a quotation rule much more likely to break (+52 / +53 / +29 pts).

**History:** an earlier version listed 13 pairs, using p approximated from bootstrap intervals. The exact test is stricter, which is why 6 remain.

#### 4.7.3 "Where and why do probes beat baselines on companion swaps?" (red box)

**Script:** `companion_decomposition.py`.

**(a) Where.**
- "Strong" pairs = pairs significant in **that model's TRAIN** run, so TEST never chose them.
- A swap is "strong" if either of its two companions forms a strong pair with the target type. Strong swaps are about 52 / 57 / 38% of all swaps.
- **% error reduction, H2 vs B2:**
  - strong swaps: +7.0 / +8.1 / +10.5%;
  - weak swaps: −0.7 / −0.8 / −0.4%, n.s.
- **Meaning:** the advantage is concentrated where companions genuinely interact. Elsewhere there is little to predict.

**(b) Beyond the rule types.** Swaps are oriented so the two companion types are in sorted order, and shifts are demeaned. Correlation gains:
- within (target type, slots, k): +0.04 / +0.06 / +0.09;
- plus the two companion types: +0.08 / +0.12 / +0.12;
- plus risk: +0.05 / +0.10 / +0.08. All above 0, TRAIN the same.

Under the "+ swap types" control the **baseline** falls to 0.13 / 0.04 / 0.04: text knows which *kinds* of rules clash, but not which specific prompts are hit harder.

**Under the strictest control:** the probe ranks better but its squared error is slightly worse (−2.5 / −2.0 / −2.3%).

#### 4.7.4 Appendix: heatmaps and RMS by k and side

**Heatmaps** (`C_heat_*`):
- Each cell is the target × companion dsig on TEST (red = companion raises risk).
- **Bold** uses the *approximate* test: p from the bootstrap interval, then BH, pairs with ≥ 5 pools. Use the exact list in 4.7.2 for claims.
- Grey = fewer than 5 pools. Blank = the two types are mutually exclusive.

**RMS by k and side:**
- noise-adjusted RMS by k, split by whether the swapped companion is **earlier** or **later** than the target;
- about equal on both sides and at every k.

### 4.8 Card D: Task

**The match.** Within a pool, every configuration appears with all 3 tasks. A task pair is the same exact ordered rule list (same rule, same slot, same companions) under two of the pool's tasks.

#### 4.8.1 Task-dots figure (red box, `D_task_dots`)

**Each row** is one exact rule in one pool, and its **three dots** are its violation rate under each of the pool's 3 tasks.

**How the rate is computed:**
- the pooled rate (Σv / Σn) over **every** TEST prompt in that pool containing that rule with that task (`task_rule_rates.csv`);
- because every configuration appears with all 3 tasks, the three dots average over exactly the same configurations, so only the task differs.

**Summary numbers** (`D_task_dots_summary.csv`):
- median best-to-worst gap per exact rule: 12 / 15 / 10 pts;
- share of rules with a gap ≥ 40 pts: 12 / 21 / 19%;
- 25 / 24 / 35 rules go from < 20% under one task to > 50% under another.

**Caveat:** these are descriptive, with no noise correction. With many prompts per dot, the noise in each dot is small.

#### 4.8.2 Panel A: task sensitivity; panel B: family (`D_task_sensitivity_family`)

**A.**
- Noise-adjusted RMS (3.9) of task-swap changes, per type: median 25 / 32 / 28 pts, **the largest factor**.
- Filled = the **response-level permutation test** (3.7) over the 3 task prompts of each (pool, configuration, rule), BH over 45 tests.
- **Result:** all 15 types are significant in every model, on TEST (p = 0.001, the minimum) and on TRAIN. This includes the near-zero types (forbidden words; title for Gemma-9B), whose effect is real but tiny.

**B. Family effect:**
- The family task minus the mean of the other two matched tasks, same configuration and rule.
- Averaged over k and configuration × target, with bootstrap intervals; filled = the interval excludes 0.
- Most family effects are within ±2 pts. Intervals that exclude 0: Analytical (Gemma-2B +7.7, Gemma-9B +4.4), Persuasive (Gemma-2B −6.4, Gemma-9B −4.5), Info (Llama −2.4) and Transform (Llama −4.2).
- Family is confounded with the particular task texts (5–18 pools each), so treat B as descriptive.

#### 4.8.3 Distribution by rule type (`D_task_distribution` + table)

**Dots:** one exact rule × task each. Box = IQR, tick = median, line = full range.

**"Task spread"** = the median over exact rules of (worst task − best task).

**Two kinds of spread:**
- **Task-driven:** number placeholders (spread 29 / 49 / 59) and number sentences.
- **Rule-driven:** letter frequency ranges from 0–100%, but its task spread is only 0 / 2 / 3. Each exact letter-frequency rule is almost always or almost never broken, whatever the task; its parameters decide.

#### 4.8.4 Limitation box

The tasks and rules were not chosen to vary in difficulty. So we can say *that* task matters and that it matters differently for different rules, but not *why*: hard task, hard for that rule, or fragile rule. That is left to the difficulty-controlled dataset.

#### 4.8.5 Task × rule interaction (red box; difference in differences)

**Script:** `task_decomposition.py`. **Spec:** `PRESPEC_task_decomposition.md` (hashed); run TRAIN then TEST on 2026-11-29.

**Method:**
1. For each (pool, configuration) with k ≥ 2, take the 3 tasks × k rules table of rates.
2. **Double-centre** it: r = p − task mean − rule mean + grand mean. Every difference in differences ("task 1 vs task 2, for rule a vs rule b") is a combination of these residuals, and the interaction is zero exactly when all residuals are zero.
3. **Noise correction (exact for independent cells):** E[Σr²] = (1 − 1/3)(1 − 1/k)·Σσ², with σ̂² = p(1−p)/(n−1) per cell.
4. Interaction variance per configuration = (Σr² − noise) / (2(k − 1)).
5. Average equally per k, then pool, then configuration. RMS = 100·√variance, with a bootstrap interval.
6. **For scale:** the task effect on a single rule, i.e. the noise-corrected spread of one rule's rate across the 3 tasks.

**Results (TEST; TRAIN almost identical):**

| | Llama | Gemma-2B | Gemma-9B |
|---|---|---|---|
| Interaction, probability (pts) | 18.9 [17.7, 20.1] | 22.2 [20.7, 23.8] | 20.8 [19.0, 22.7] |
| Interaction, rules with mean rate 10–90% (pts) | 28.4 | 31.7 | 34.0 |
| Interaction, logit (units) | 0.70 | 0.89 | 0.78 |
| Task effect on a single rule, for scale (pts) | 19.1 | 22.3 | 20.7 |

**Reading:**
- The interaction exists on every scale and split (every variance interval above 0).
- It is **about as large as the task effect on a single rule**. So almost all of the task effect is rule-specific: within one prompt, a task that raises one rule's risk does not raise the others' by the same amount. A single "task difficulty" number per task cannot describe it.
- Why it happens (hard task vs fragile rule) is the next dataset's question.

#### 4.8.6 Where and why do probes beat baselines on task? (red box)

**(a) Where.**
- H2 vs B2 error cut on all task swaps: 14.8 / 8.5 / 13.0% (TEST).
- On high task-sensitivity types (median split on the TRAIN permutation excess): 16.5 / 13.3 / 19.5%.
- On low task-sensitivity types: 11.9 / 3.7 / 2.4%, significant only for Llama (TEST) and Gemma-2B (TRAIN).
- So the advantage is concentrated where the task matters most.

**(b) Beyond rule type, k, slot, task families and risk decile.**
- Correlation gain +0.16 / +0.10 / +0.14, all above 0, TRAIN the same. The baseline keeps 0.13 / 0.14 / 0.11; the probe keeps 0.28 / 0.23 / 0.25.
- Error cut under that control: +7.2 / +1.2 (n.s.) / +5.9%.

**(c) The interaction.**
- The observed residuals r are compared with each predictor's residuals, computed the same way from its predictions.
- Correlation gain +0.18 / +0.16 / +0.19 and error cut 14.7 / 10.0 / 14.1%, all above 0 and the same on TRAIN.
- **The probe predicts which tasks hurt which rules better than the text baseline, in every model.** This is the primary decision rule of the spec, and it is met.

### 4.9 Evaluation 1: who will break which rule (frozen prespec)

**Table:** NLL reduction (primary) with interval, AUROC gain, and "x/15 types", for #1, #2, #5 and #6 (3.12).

**Results:**
- Every comparison (#1, #2, #5, #6) improves NLL in every model; 6 of 6 primary cells survive Holm and 12 of 12 survive BH (`tables/comp_multiplicity_noattn.csv`).
- AUROC levels: read them from the page's predictor table (Table 2 in the figure registry); the best-AUROC figures in the 29 Nov version of this guide may have come from an attention predictor, so they are not repeated here.

**Predictor table:** each predictor's TEST NLL and AUROC.

### 4.10 Evaluation 2: does the predictor forecast how risk changes? (frozen prespec)

**Table:** Δ-MSE ×10⁻³ (3.10) on all matched contrasts of each card, macro-averaged with the paper's weights and 22-pool paired intervals.

**Results:**
- **#2 B2 → H2** is positive on Position, Append, Companion and Task in all three models.
- 23 of 23 significant primary cells survive Holm across 24, and 43 of 43 significant cells survive BH across 48 (`tables/comp_multiplicity_noattn.csv`).

---

## Part 5. Caveats to know before presenting

1. **Predictor labels:** see the box at the top. Use H1 = S+H and H2 = S+R+H.
2. **5 responses per prompt** (the plan originally said 20). Every per-prompt rate is noisy. That is why we use noise-adjusted RMS, Δ-MSE (where noise cancels) and response-level permutation tests. Absolute correlations are attenuated by this noise.
3. **Exploratory vs frozen** (3.13): last − middle, every "where/why" box, the append and subset-append decompositions, and the companion and task decompositions came after TEST was seen. They are mitigated by hashed specs, TRAIN-first runs and the all-three-models rule. Say so on the slide.
4. **Approximate tests in three places:**
   - the per-k Holm "largest p = 0.021" (p from bootstrap intervals);
   - the bold cells in the companion heatmaps;
   - (card D panel A now uses the exact permutation test.)

   The main claims rely on exact tests: sign-flip and permutation.
5. **Intervals are pointwise.** There is no correction across the many intervals on the page, except where Holm or BH is stated.
6. **Design gaps:**
   - no strict 9→10 append step (and no TRAIN 5→6 or 6→7), covered by the subset append;
   - k = 6 and 10 orders are near-COA;
   - at low k on TRAIN only neighbouring rules co-occur. TEST has all subsets.
7. **Family (card D, B)** is confounded with the specific task texts. It is descriptive.
8. **Gemma-9B came later** and was added by a hashed addendum to the prespec.
9. **Bootstrap p-values for slopes** are approximate (percentile bootstrap).

---

## Part 6. Questions you are likely to get

**"Why resample pools and not prompts?"**
Prompts inside a pool share the same 10 exact rules and the same 3 tasks, so they are not independent. Pools are the randomly split unit. Resampling prompts would give far too narrow intervals.

**"Is last − middle cherry-picked?"**
It was chosen after seeing TEST. But it was run on the 50 TRAIN pools first, under a hashed spec, and agrees there (p < 0.001 in all three models). It is also positive at every k from 3 to 10 in every model.

**"1–2 pts is small. Why care?"**
That is the average shared effect. Per rule type the position effect is 5–30 pts (RMS) and can flip direction between models; quotation is safer last for the Gemmas and riskier last for Llama. The average is the part that generalises; the per-type part is why you need a per-prompt predictor.

**"Doesn't the probe just know which rules are risky?"**
We tested this directly. After removing rule-type averages *and* risk-level averages, the probe's correlation with the position shifts stays at 0.20–0.27, while the baseline's drops to 0.03–0.12. Coarse risk bins would let a risk-only probe keep about half its gain; here the gain does not drop at all.

**"Is the plateau in the k curve real?"**
No. The early rise came from averaging in the rule that was pushed out of last place: it loses the last-slot penalty and is 1/k of the retained rules. Without it, the per-rule cost is constant (Gemma-9B), grows (Llama) or slightly shrinks (Gemma-2B). An independent, position-balanced measure (the subset append) agrees, with 42/42 steps significant.

**"Why does Δ-MSE not need a noise correction?"**
The binomial noise in the observed change adds the same expected amount to both predictors' squared error, because neither predictor saw those responses. It cancels in the difference.

**"What is a permutation test here, in one sentence?"**
If the factor did not matter, the responses (or slot labels) would be interchangeable within a context. We reshuffle them 1,000 times and ask how often chance produces as much variation as we observed.

**"Why does the probe not help on weak companion pairs?"**
There is little real effect to predict there. The probe's advantage is concentrated where companions genuinely interact (strong pairs, picked on TRAIN).

**"Does the task finding say tasks are hard?"**
No. It says the task changes a rule's risk, by different amounts for different rules. Why (task difficulty vs rule fragility) needs the difficulty-controlled dataset.

---

## Part 7. Where everything lives

| What | Where |
|---|---|
| Page builder | `pilots/results_page_v2/build_v2.py` → `page/index.html`, `page/figures/` |
| Frozen TEST tables (Eval 1, Eval 2, RMS, slot curves, failure) | `results/k10_paper/test/tables/` |
| Exploratory tables used on the page | `pilots/results_page_v2/tables/` (each with a `*_SOURCE.txt` noting which Mac run it came from) |
| Exploratory specs (hashed) | `pilots/results_page_v2/PRESPEC_*.md` + `.sha256` |
| Exploratory scripts | see Part 8 for the scripts added after 29 Nov; earlier: `sig_last_mid.py`, `last_slot_shift.py`, `position_decomposition.py`, `position_risk_control.py`, `append_decomposition.py`, `subset_append.py`, `companion_decomposition.py`, `task_decomposition.py` |
| Shared statistics code | `src/mife/k10paper/ev/` (stats.py = bootstrap and weights; sigtests.py = sign-flip, Holm, slopes; position2.py = position contrasts and permutation; eval1.py; eval2.py; matches.py) |
| Frozen TEST prespec and change log | `results/k10_paper/prespec/` (`K10_TEST_PRESPEC.md`, Gemma-9B addendum, `CHANGES.md`) |
| Dataset design | `pilots/high_k/DATASET_DESIGN.md` |
| Running log of requests | `docs/handoff/SESSION_LOG_new_account.md` |

Seeds:

| Seed | Used for |
|---|---|
| 20261203 | bootstrap, B = 10,000 |
| 20261129 | sign-flip (100,000 flips) and the companion and task permutations |
| 20261128 | the position slot-shuffle permutation |

---

## Part 8. Methods added after 29 November (statistical review and later)

Each item: what it answers, how it is computed, how it is tested, and where its spec, code and tables are. All are **exploratory** (chosen after the K10 TEST set was opened). Each spec was hashed before its run (`results/k10_paper/prespec/CHANGES.md`), and each is reported with its TRAIN (out-of-fold) replication. Paths are relative to `pilots/results_page_v2/` unless they start with `results/` or `pilots/`.

### 8.0 Ordering-corrected position size
A slot's risk averages a few orderings, and those orderings also move the other rules. The frozen position RMS counted that arrangement variation as position. The corrected estimator subtracts the within-slot variance across orderings, and it is validated by shuffled slot labels giving ≈ 0 at k ≥ 3. Code `src/mife/k10paper/ev/position_rms_ordercorr.py`; tables `results/k10_paper/test/tables/position_rms_ordercorr*.csv`. The frozen binomial-only table is kept as the pre-specified version.

### 8.1 Encompassing regression ("why do probes win")
Question: does the probe's predicted shift carry information beyond the baseline's, once rule type and risk level are held fixed? Method: weighted least squares of the observed shift on B2's and H2's predicted shifts together, with cell fixed effects crossed with tenths of B2-predicted risk (control `type_risk`; `strict` is shown as supporting only). The weight on H2 (β_H2) > 0 means the probe adds information. R²_true and calibration slopes are reported beside it. Applied to position, ordering-averaged position, append, companion and task. Spec `PRESPEC_encompassing.md`; code `encompassing.py`; tables `tables/encompassing_{train,test}.csv`. Reading rule fixed in the spec; met for all 5 factors × 3 models on TEST.

### 8.2 Additive companion model
Each companion type gets an additive effect θ on each target type, fitted to strict one-companion swaps (shift = θ_incoming − θ_outgoing). Effects are reported relative to the median companion, with BH within model over cells with ≥ 6 pools. A noise-corrected additivity check gives the share of swap variation that the additive model explains. Spec `PRESPEC_companion_additive.md`; code `companion_additive.py` (synthetic self-tests); tables `tables/companion_additive_*`.

### 8.3 Append: subset measure and one shape test
A strict append also pushes the former-last rule out of the last slot, which confounds it with position. The primary measure is the **subset append**: set-level risk of the rules in middle slots over balanced orders, at every step 3 → 4 … 9 → 10. One shape test fits mean, linear trend and curvature by orthogonal polynomials, with Holm across the 6 trend / curvature tests per split. Specs `PRESPEC_subset_append.md`, `PRESPEC_append_trend.md`; code `subset_append.py`, `append_trend.py`; tables `tables/append_trend_*`. The strict curve is kept as descriptive.

### 8.4 Inference hygiene: per-type claims, between-model tests, equivalence
- **Per-type tables** (last − middle, last − first, k10 − k1): delete-one-pool **jackknife-t** intervals (21 df on TEST), with **BH within each 45-test table**. DerSimonian–Laird partial pooling is a check.
- **Between-model differences:** paired over pools, with BH.
- **"No effect / equal / flat" claims:** two one-sided tests (**TOST**) with margins fixed in the spec (±1 pt for the pushed-out rule, ±2 pts for task families).

Spec `PRESPEC_inference_hygiene.md`; code `inference_hygiene.py`; tables `tables/hyg_*`.

### 8.5 Matched-pair position test and the last-slot shift
- **Matched pairs:** only the target moves and the other rules keep their order, so arrangement cannot explain a shift. Observed shifts plus encompassing β, k = 3..7. Spec `PRESPEC_matched_position.md`; tables `tables/matched_position_*`.
- **Last-slot shift:** risk at the last slot minus the mean over slots 2..k−1, with Δ-MSE per comparison. Spec `PRESPEC_last_slot_shift.md`.

### 8.6 Completion pass
- **Noise-corrected error cut:** the share of the baseline's noise-free MSE that the probe removes, (MSE_B − MSE_H) / (MSE_B − noise), with binomial noise removed exactly. This is the "where" rows of every card.
- **Task × rule interaction and variance split:** k ≥ 3, with a response-cross-fitted 10–90% subset.
- **Per-type sizes** with jackknife-t + BH (the size figures).
- **Holm / BH sensitivity** for Evaluation 1 and 2 (recomputed for the narrowed families in `tables/comp_multiplicity_noattn.csv`).
- **Evaluation 1 extras:** macro NLL over types, NLL after recalibration (Platt, fitted on TRAIN out of fold), and within-type AUROC.
- **Leave-type-out** intervals, the **truncation sensitivity** (responses that hit 2,048 tokens removed), and the decoding caveat.

Spec `PRESPEC_completion.md`; code `completion_a.py`, `completion_b.py`, `fig_sizes.py`; tables `tables/comp_*`.

### 8.7 Cross-fitted TRAIN splits
The strong / weak companion pairs and the high / low task-sensitivity types are chosen on 4 TRAIN folds and scored on the 5th, so the TRAIN subset rows are not selected and scored on the same data. Spec `PRESPEC_crossfit_splits.md`; tables `tables/crossfit_*_train.csv`.

### 8.8 New claims N1–N4
- **N1 Choosing the order:** for each context, pick the ordering a predictor rates safest, and score it by the exact observed violation of that ordering (off-policy over observed orderings). Gain over a random ordering, the H2 − B2 difference, and the share of the leave-one-response-out oracle's gain.
- **N2 Clustering:** the variance ratio of failures per response against independence, and all-followed against the independence prediction.
- **N3 Arrangement:** the noise-corrected size of moving the *other* rules with the target's slot fixed, against the slot effect, plus the encompassing β.
- **N4 Noise-free variance explained:** R²_true per factor and predictor.

Spec `PRESPEC_new_claims_N1_N4.md`; code `new_claims.py`; tables `tables/n{1,2,3}_*`, `tables/n4_r2true_summary.csv`.

### 8.9 Awkwardness (task card box)
Awkwardness A of a (model, task, exact rule) is how far the model's **rule-free** responses to the task (20 per task, no rules in the prompt) are from following the rule: verifier pass rate and, for 13 types, a continuous distance, z-scored within type on TRAIN cells. It uses no rule-bearing response or label. A, the observed rates and each predictor are double-centred within each pool and configuration, so task and rule averages play no part. Per-type stacking is fitted out of fold on TRAIN, and the TRAIN coefficients are applied to TEST.
- **Overlap share:** 1 − [MSE(B2+A) − MSE(H2+A)] / [MSE(B2) − MSE(H2)], with A added to **both** predictors. TEST 16% / 25% / 16%; every upper bound is below 50%.
- **Pre-registered share** (A added to the baseline only): 41% / 71% / 36%. It is reported only as "gap closed", because it also counts A's own predictive value.
- **Other rows:** A's own value beyond H2; the correlation with the interaction; the 13-type and other-models variants.

Specs `pilots/awkwardness/PRESPEC_awkwardness.md`, `PRESPEC_awkwardness_overlap.md` (written after the task results were seen); code `pilots/awkwardness/code/analysis.py`, `overlap.py`; tables `tables/awk_*` (copies; see `tables/awkwardness_SOURCE.txt`).

### 8.10 Task extras (task card box)
- **Shared vs rule-specific part** (part B): a task's effect on rule r in configuration c splits into the part shared by all of c's rules (the task mean over rules minus the configuration mean) and the rule-specific part (the interaction). The noise-free error that H2 removes relative to B2 is computed on each part, with exact binomial noise, k ≥ 3. TEST: 21% / 11% / 15% on the shared part, 22% / 14% / 19% on the rule-specific part. The shared part is measured from outcomes, not designed, so it is **not** a difficulty claim.
- **Decoding awkwardness** (part A, "test c"): ridge per rule type, from the hidden state at H2's layer (random projection to 1,024) plus the rule embedding, against the text embeddings, to the double-centred A. The penalty is chosen by pooled out-of-fold R² on TRAIN, and the TRAIN fit is applied to TEST. The R² difference hidden − text is +0.08 / +0.04 / +0.06 on TEST. The grid was widened from 10⁵ to 10⁹ before the TEST run (logged deviation).

Spec `pilots/k10_task_extras/PRESPEC_task_extras.md`; deviation `DEVIATION_partA_grid_2026-12-02.md`; code `pilots/k10_task_extras/code/extras.py`, `decode_awk.py`; tables `tables/partA_*`, `tables/partB_*`.

### 8.11 Truncation numbers
0.45% / 0.34% / 0.01% of TEST responses hit the 2,048-token limit; 0.54% / 0.37% / 0.01% of response × rule checks do, because prompts with more rules are truncated more often. The rate rises with k (Llama 0.09% at k = 1, 1.9% at k = 10). Code `trunc_rates.py`; tables `tables/trunc_rates_{train,test}.csv`.

### 8.12 Difficulty-dataset confirmation (sealed)
Twelve K10 claims (P1–P12) will be re-tested on the difficulty dataset's sealed TEST set, with pass rules, jackknife-t on 12 pools and Holm across the family, frozen in `results/k10_paper/prespec/CONFIRMATION_difficulty_2026-12-02.md` (+ amendment removing attention). The fuller difficulty pre-specification is a draft (`DRAFT_DIFFICULTY_TEST_PRESPEC_2026-12-02.md`, not frozen). No difficulty result exists yet; the K10 paper can only say that these claims will be re-tested.
