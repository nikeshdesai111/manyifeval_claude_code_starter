# K10 dataset design: how every prompt is built

This is the main dataset. It is the original ManyIFEval-based design (groups, rule pools, chains, COA orderings, S3 split), run with up to **10 rules per prompt instead of 5**. This document describes how the prompts are built for TRAIN and for TEST, with every count recomputed from the build code.

Sources: `pilots/high_k/PRESPEC.md`, `code/build.py`, `code/coa.py`, `code/search_orderings.py`, `code/orderings_k6_k10.json`, `data/split_check_k10.md` (branch `claude/project-thread-sb613c`). The counts below were rerun from `coa.py` and the `build.py` logic on 2026-11-27.

---

## 1. Ingredients

### 1.1 Rule types

ManyIFEval has **15 instruction types** with official verifiers. Three sets of them are mutually exclusive, meaning a prompt can hold at most one member of each set:

| Exclusive set | Members |
|---|---|
| Keywords | `keywords:existence`, `keywords:frequency` |
| Case | `change_case:english_capital`, `change_case:english_lowercase`, `change_case:capital_word_frequency` |
| Length | `length_constraints:number_words`, `number_sentences`, `number_paragraphs` |

The other **7 types are "universal"** and fit with everything: `forbidden_words`, `letter_frequency`, `number_placeholders`, `number_bullet_lists`, `title`, `quotation`, `no_comma`.

The largest set of mutually compatible types is therefore **7 universal + 1 per exclusive set = 10**. This is why k stops at 10. It is also ManyIFEval's own maximum.

### 1.2 Tasks and groups

- All **216 ManyIFEval tasks** are used, in the frozen **72 groups of 3 tasks** (a proposed task-family grouping, not official labels).
- **Split S3:** **50 TRAIN groups** (150 tasks) and **22 TEST groups** (66 tasks).
  - TRAIN is split into 5 CV folds of 10 groups (`results/cv_s3/folds.json`).
  - No task, and no related task unit, appears in both splits.

### 1.3 The rule pool of each group (10 exact rules)

Each group has **one fixed pool of 10 exact rules**. An exact rule is a type plus its parameters, for example "at least 3 placeholders". All 3 tasks in the group use the same 10 exact rules.

- **6 frozen rules:** each group keeps the 6 exact rules it had in the original dataset. These were sampled from the released code's default parameter generators, with D3 feasibility checks.
- **4 new rules** fill the pool up to 10 types:
  - first, every universal type the frozen 6 lack;
  - then, for each exclusive set the frozen 6 do not use yet, one member of that set.
  - **Choosing the member for an open set:** the build picks the member used by the fewest groups so far (frozen uses counted first), with a seeded tie-break. This evens out coverage across the 72 groups.
  - **Parameters:** sampled from the released code's default generators (`rule_sampler.sample_params`). A draw is rejected if it creates a D3 contradiction with the rules already in the pool.
  - If a pool cannot be completed, the build retries up to 50 times; after the first 10 tries, the balanced choice of member is replaced by a random one.
- **Feasibility checks**, per (group, task), written to `pool_checks.csv`. All passed:
  1. The 10 types are pairwise compatible.
  2. There is no D3 contradiction proof.
  3. A constructed witness response passes all 10 official verifiers on that task's text.

  Because one response satisfies the whole pool, **every subset of the pool, and so every prompt, is satisfiable**.
  - This is feasibility only, with no relevance filter (same as the original).
  - ManyIFEval's per-task `not_conflict_rules_list` is ignored, as in the original. How many pool types fall outside it is only counted for information.

**Resulting coverage** (number of groups whose pool contains each type):

| Type | TRAIN groups (of 50) | TEST groups (of 22) |
|---|---|---|
| 7 universal types | 50 | 22 |
| existence / frequency | 25 / 25 | 11 / 11 |
| english_capital / english_lowercase / capital_word_frequency | 18 / 15 / 17 | 8 / 8 / 6 |
| number_words / number_sentences / number_paragraphs | 18 / 15 / 17 | 6 / 8 / 8 |

- **Pairs:** all **98 compatible type pairs** appear in at least 1 TRAIN group and at least 2 TEST groups, and 89 pairs appear in 3 or more TEST groups.
- **Exact rules:** there are 291 distinct exact rules (213 in TRAIN, 103 in TEST, 25 in both). The overlap comes from parameter-free rules such as `no_comma`.

### 1.4 Prompt text

```
<task text>

Your response should follow the instructions below:
- <rule 1 text>
- <rule 2 text>
...
- <rule k text>
```

- This is ManyIFEval's own serializer, which reproduces every released prompt byte for byte.
- The character span of each rule is recorded, so the features can attend to each rule's tokens.
- **Positions** are numbered 1..k from the top.

---

## 2. Chains: which rule subsets appear (TRAIN and TEST)

### 2.1 Chain order

For each group, a seeded random shuffle puts the 10 pool rules in a fixed **chain order**:

- the seed is `derive_seed(2026112610, "chain", group)`;
- the rules are labelled **A B C D E F G H I J** in that order.

The labels are just names for positions in the chain order. Each group has its own random order, so "A" is a different rule in each group.

### 2.2 The 10 cyclic chains plus the full pool

- **Chains 1..10:** chain *c* starts at the *c*-th rule and walks around the order cyclically. Its **nested prefixes** of length k = 1..9 are its subsets.
- **Chain 0:** the full pool at k = 10.

| Chain | k=1 | k=2 | k=3 | ... | k=9 |
|---|---|---|---|---|---|
| 1 | {A} | {A,B} | {A,B,C} | ... | {A..I} |
| 2 | {B} | {B,C} | {B,C,D} | ... | {B..J} |
| ... | | | | | |
| 10 | {J} | {J,A} | {J,A,B} | ... | {J,A..H} |
| 0 | | | | | k=10: {A..J} |

This is the 10-rule analogue of the original "sample 6, chains of 5" design.

Properties, all asserted in `check_design`:

- **Nesting:** within a chain, each k-subset is contained in the (k+1)-subset.
- **Balanced rule frequency:** at every k, each rule appears in **exactly k** of the 10 subsets.
  - Since every subset at a given k has the same number of orderings (section 3), **each rule appears equally often at every k** within each (group, task).
  - So rule composition does not change with k, and the pooled k effect is not caused by which rules land at which k.
- **Subsets at each k:** k = 1 has all 10 singletons and k = 9 has all 10 nine-rule subsets. So chains already cover all C(10,k) subsets at k = 1, 9 and 10.
  - **Note:** C(10,9) = 10, and each 9-rule subset is "everything except one rule", so the 10 chains hit all of them.
  - At k = 2..8, the chains hold only **10 cyclic windows** out of C(10,k) possible subsets.

### 2.3 Companion combinations in TRAIN (chains only)

Because chain subsets are **cyclic windows**, a rule's companions in TRAIN are always its neighbours in the chain order.

**Distinct companions a given rule ever has, out of 9 possible:**

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Distinct companions | 0 | 2 | 4 | 6 | 8 | 9 | 9 | 9 | 9 | 9 |
| Distinct companion sets in TRAIN | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 1 |
| All possible companion sets, C(9,k-1) | 1 | 9 | 36 | 84 | 126 | 126 | 84 | 36 | 9 | 1 |

**Chain subsets containing both of two rules, by their cyclic distance in the chain order (TRAIN, per group):**

| Distance | k=2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|
| 1 (neighbours) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| 2 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
| 3 | 0 | 0 | 1 | 2 | 3 | 4 | 6 | 8 |
| 4 | 0 | 0 | 0 | 1 | 2 | 4 | 6 | 8 |
| 5 (opposite) | 0 | 0 | 0 | 0 | 2 | 4 | 6 | 8 |

- Every pair of rules in a pool co-occurs **from k = 6 upward**, and at k = 10.
- At low k, only near neighbours co-occur. This is the same structural limitation as the original chains.
- Across groups the chain order is random, so any given pair of types appears at all distances somewhere in the data.
- TEST removes the limitation entirely (section 4).

---

## 3. Orderings (COA): which orders each subset is shown in

Each chain subset of size k is shown in **k(k-1) different orders**: 1, 2, 6, 12, 20, 30, 42, 56, 72, 90 for k = 1..10. The orders come from a **strength-two component orthogonal array (COA)** built over the subset's rules in chain order.

- **How a row becomes an order:** each COA row σ is a permutation of 0..k-1. Position p gets the subset's σ[p]-th rule.
- **Goal:** under an exact COA, every **ordered pair of rules** occupies every **ordered pair of positions** exactly once.
  - This makes position effects and pairwise order effects estimable without confounding.
  - It uses k(k-1) orders instead of all k! permutations.

| k | Orderings | Construction | Exact COA? |
|---|---|---|---|
| 1 | 1 | identity | yes (trivial) |
| 2 | 2 | both permutations | yes |
| 3 | 6 | all 6 permutations | yes |
| 4 | 12 | the 12 even permutations (A4) | yes |
| 5 | 20 | affine maps i → a·i + b mod 5 (a = 1..4, b = 0..4) | yes |
| 6 | 30 | 5 stacked Williams squares, frozen relabellings | **no (near-COA)** |
| 7 | 42 | AGL(1,7): i → a·i + b over GF(7) | yes |
| 8 | 56 | AGL(1,8) over GF(8) | yes |
| 9 | 72 | AGL(1,9) over GF(9) | yes |
| 10 | 90 | 9 stacked Williams squares, frozen relabellings | **no (near-COA)** |

**k = 1..5:** these are the original design's exact templates. The build asserts they are identical to `mife.design.coa_template(k)`.

**Why k = 6 and 10 are special:** an index-1 strength-two COA with k(k-1) rows would be equivalent to a projective plane of order 6 or 10, and neither exists. To keep k(k-1) rows (30 and 90):

- k - 1 **Williams squares** are stacked. Square 1 uses the identity labelling. Squares 2..k-1 use relabellings found once by simulated annealing (`search_orderings.py`), which minimise each cell's deviation from the ideal count of 1.
- The relabellings are frozen in `orderings_k6_k10.json`.
- A relabelled Williams square is still a Williams square, so two properties stay **exact**:
  - **Position balance:** every rule appears at every position equally often (k-1 times per subset).
  - **Immediate-neighbour balance:** every ordered pair of rules is adjacent equally often (k-1 times).
- Only the full pairwise (any two positions) balance is approximate. Counts of position-pair × rule-pair cells:

| k | Cells | Count 0 | Count 1 (ideal) | Count 2 | Count 3 | % ideal |
|---|---|---|---|---|---|---|
| 6 | 900 | 120 | 660 | 120 | 0 | 73% |
| 10 | 8,100 | 1,700 | 4,760 | 1,580 | 60 | 59% |

**Properties checked at every k for every subset:** distinct rows, exact position balance, and exact immediate-neighbour balance. At k = 1–5 and 7–9, the exact strength-two property is also checked.

**What a rule's exposure looks like in TRAIN, per (group, task):**

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Prompts containing a given rule | 1 | 4 | 18 | 48 | 100 | 180 | 294 | 448 | 648 | 90 |
| ...at each position | 1 | 2 | 6 | 12 | 20 | 30 | 42 | 56 | 72 | 9 |

Every rule gets identical exposure at every (k, position). Because chains are nested, a chain's first rule is in every one of its prefixes, and in k-1 of the k(k-1) orderings of each prefix (exactly 1 at k = 1) it sits at position 1. That gives a matched comparison: same rule, same position, more rules after it.

---

## 4. TRAIN vs TEST

### 4.1 TRAIN (50 groups): chains with COA only

| | Per group | Per group × task | TRAIN total (150 group-tasks) |
|---|---|---|---|
| Configurations (subset × ordering) | 2,500 | | |
| Prompts | 7,500 | 2,500 | **375,000** |
| Rule rows | | 18,310 | 2,746,500 |

**Configurations per group by k:** 10, 20, 60, 120, 200, 300, 420, 560, 720 and 90. This is 10 subsets × k(k-1) orderings at k = 1..9, plus 1 subset × 90 orderings at k = 10.

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| TRAIN prompts | 1,500 | 3,000 | 9,000 | 18,000 | 30,000 | 45,000 | 63,000 | 84,000 | 108,000 | 13,500 |

### 4.2 TEST (22 groups): the same chains, plus every other subset

TEST first gets **exactly the same chain configurations as TRAIN**: 2,500 per group with COA orderings. These are flagged `is_original = true`.

- **Chain prompts:** 165,000.
- **Expansion:** as in the original (`src/mife/expansion_s3.py`), TEST then adds **every subset of the pool that no chain holds**, so TEST contains **all C(10,k) subsets at every k**. That is all 1,023 non-empty subsets per pool.
  - Expansion subsets are flagged `is_original = false`, `chain_index = -1`.
  - **Base order:** a new subset's rules are in chain-order rank (for example {A, C, F}).
  - **IDs:** `subset_id = {group}-s{labels}-k{kk}`, for example `g07-sACF-k03`.

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| All subsets C(10,k) | 10 | 45 | 120 | 210 | 252 | 210 | 120 | 45 | 10 | 1 |
| From chains | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 1 |
| Added by expansion | 0 | 35 | 110 | 200 | 242 | 200 | 110 | 35 | 0 | 0 |

That's 932 added subsets per pool.

**Orderings of the expansion subsets** (Nicky's choice 2026-11-26 18:59; a deviation from the original, which used the full COA here): each added subset gets **2k Williams orderings**.

- **Odd k:** a Williams square plus its mirror.
- **Even k:** a Williams square plus its negated-label twin (at even k the mirror would repeat rows).
- **k = 2 and 3:** only 2 and 6 orderings exist, which equals the full COA.
- **Exact properties:** every rule sits **twice at every position**, and every ordered pair is **adjacent exactly twice**.
- **Not exact:** pairwise position balance beyond neighbours. Counts of position-pair × rule-pair cells per subset:

| k | Orderings | Count 0 | Count 1 | Count 2 |
|---|---|---|---|---|
| 4 | 8 | 64 | 64 | 16 |
| 5 | 10 | 200 | 200 | 0 |
| 6 | 12 | 576 | 288 | 36 |
| 7 | 14 | 1,176 | 588 | 0 |
| 8 | 16 | 2,304 | 768 | 64 |

(With 2k rows and k(k-1)·k(k-1) cells, most cells are necessarily empty. Full coverage would need the full COA.)

**Expansion size by k:**

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Total |
|---|---|---|---|---|---|---|---|---|
| Added configurations per task | 70 | 660 | 1,600 | 2,420 | 2,400 | 1,540 | 560 | 9,250 |
| Added TEST prompts (66 tasks) | 4,620 | 43,560 | 105,600 | 159,720 | 158,400 | 101,640 | 36,960 | **610,500** |

For comparison, the full COA on the added subsets would have needed 1,356,300 prompts, and one ordering each would have needed 61,512. Both modes remain available in the build (`--test-orderings full|one`).

**All TEST prompts by k (chains + expansion):**

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| TEST prompts | 660 | 5,940 | 47,520 | 113,520 | 172,920 | 178,200 | 129,360 | 73,920 | 47,520 | 5,940 |

**Why TEST has more:** Evaluation 2 (position, append k → k+1, companion and task effects) needs every companion combination, which the cyclic chains cannot provide. TRAIN keeps the chain-only design used for fitting and tuning.

### 4.3 Totals per model

| | Prompts | Responses (×5) | Rule rows | Rule checks (×5) |
|---|---|---|---|---|
| TRAIN | 375,000 | 1,875,000 | 2,746,500 | 13.7 M |
| TEST chains | 165,000 | 825,000 | 1,208,460 | 6.0 M |
| TEST expansion | 610,500 | 3,052,500 | 3,318,480 | 16.6 M |
| **All** | **1,150,500** | **5,752,500** | **7,273,440** | **36.4 M** |

**Models:** Gemma-2-2B-it, then Llama-3.1-8B-Instruct, then Gemma-2-9B-it. Every model gets the identical prompt set.

---

## 5. IDs and reproducibility

**IDs:**

| ID | Format |
|---|---|
| Chain configuration | `{group}-c{chain}-k{kk}-o{row}`; chain 0 = full pool |
| Expansion configuration | `{group}-s{labels}-k{kk}-o{row}` |
| Prompt | `hk-{config_id}-t{task_key}` |
| Rule | frozen rules keep their original rule ids; new ones are `{group}-x1..x4` |

**Per prompt:** ordered rule ids and types, position, `origin` (frozen or new), character spans, `n_new_rules`, `is_original` and `chain_index`.

**Seeds:** the master seed is `2026112610`. Derived seeds:

| Step | Seed |
|---|---|
| Open-slot balancing | `"balance"` |
| Pool extension, per group | `"extend", group` |
| Chain order, per group | `"chain", group` |
| Generation, per sample | `derive_seed(generation_seed, "vllm", model, run, prompt, sample)` |

**Decoding:** 5 completions per prompt, at most 2,048 new tokens, BF16 vLLM.

| Model | Temperature | Top-p | Source |
|---|---|---|---|
| Llama | 0.6 | 0.9 | frozen settings |
| Gemma | 0.6 | 0.9 | proposed; Gemma has no official defaults |

**Worklist:** TRAIN prompts come first, so chunks 0–15 of 48 hold TRAIN and early results need no TEST data.

**Hashes:** `design_summary.json` records the SHA-256 of `prompts.parquet` and `prompt_rules.parquet`. Tokenization refuses to run if the prompts changed after another model was tokenized.

---

## 6. Differences from the original 5-rule design

| | Original | K10 |
|---|---|---|
| Pool per group | 6 exact rules | 6 frozen + 4 new = 10 |
| Chains | 6 cyclic chains, k = 1..5 | 10 cyclic chains, k = 1..9, plus the full pool at k = 10 |
| Orderings | exact COA, k(k-1) | exact COA except near-COA at k = 6 and 10 |
| TEST expansion | all C(6,k) subsets, full COA | all C(10,k) subsets; added subsets get 2k Williams orderings |
| Split | S3 50/22 | same |
| Completions | 20 | 5 |
| Models | Llama-8B, Qwen3-8B | Gemma-2-2B, Llama-8B, Gemma-2-9B |

**TEST stays sealed:** its prompts are generated, but no TEST labels, features or predictions are read until a TEST pre-specification is frozen and Nicky says go.
