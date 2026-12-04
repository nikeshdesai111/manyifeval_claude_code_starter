# Section 1 — draft v1 (2026-12-03)

Writing mode, against `paper/PAPER_OUTLINE.md` v2 (§1, ≈ 1.1 pages; Figure 1 on page 2), `PAPER_STRATEGY.md` v3
(spine, contributions, decided motivation) and `paper/CITATION_MAP.md`. Citation keys are from `paper/refs.bib`.

---

## 1 Introduction

A request to a language model rarely carries a single instruction. Users and agent frameworks attach constraints on
length, format, wording and content to a task, and the model has to satisfy all of them at once. Often it does not:
compliance falls as instructions accumulate \citep{harada2025instructions,jaroslawicz2025many}. Extending ManyIFEval
to ten instructions per prompt, we find that the share of responses satisfying every instruction falls from 74–87%
with one instruction to under 4% with ten, in each of three open-weight models (Figure 1).

Violations are usually discovered after the fact. Detecting one costs a full response and a retry, failing to keep a
user's constraints has practical costs in long-context and agentic systems
\citep{robinette2026repeatedly,wang2026compaction}, and many instructions have no automatic checker at all. A
forecast of which instructions a model is likely to break, made before it generates anything, would let a system
restate or reorder a risky instruction, route the request, or check only where needed. Instructions whose compliance
a program can verify \citep{zhou2023ifeval} make such a forecast measurable.

Two lines of work suggest that it is possible. Compliance depends on visible properties of the prompt, such as the
number of instructions, their order and their types \citep{harada2025instructions,zeng2025order,purpura2026mosaic}.
And a model's state before generation carries information about how it will behave: linear probes on the state after
the prompt predict whether a response follows a single instruction \citep{heo2025know}, and pre-generation
activations predict behaviours and success rates \citep{ashok2025predict,lugoloobi2026encode}. What remains open is
whether the model's own state adds to what a reader of the prompt text could infer, for each instruction in a
prompt with several, and whether it tracks how risk changes when the prompt changes. A frozen prompt embedding alone
can predict a model's expected outcomes \citep{hasanaliyev2026expected}.

Existing prompts cannot answer this cleanly. In ordinary prompts, and in ManyIFEval's own, the number of
instructions, their order, which instructions appear together and the task change together, and any predictor can
exploit which instruction is present. We therefore extend ManyIFEval to ten instructions with a controlled design in
which tasks share instruction pools and instructions appear in balanced subsets and orders (Figure 2). This lets us
change one factor at a time (an instruction's position, the number of instructions, one companion, or the task)
with everything else fixed. Five responses per prompt from each of three models, each instruction checked by its
verifier, give a violation probability per instruction and prompt. We fit one
logistic probe per instruction type on the model's hidden state at the final prompt token and compare it with
matched regressions on frozen text embeddings of the prompt and the instruction, using the same heads, structural
features and tuning.

The hidden state forecasts violations better than the text in every model: within an instruction type, the probe
mis-ranks 12–18% fewer violated–followed pairs than the text baseline. It also better predicts how violation risk
shifts under each of the four controlled changes. The gap is largest for position and task, the two factors whose
effects the text reveals least. Among instructions of the same type and predicted risk, and after removing sampling
noise, the text baseline explains 0.3–1.4% of the variation in position shifts and 2–8% in task shifts, the probe
12–14% and 15–26%. The task, the factor with the largest effect, acts mostly in a way specific to the instruction
rather than as a shift shared by all instructions of a prompt, and the probe captures that pattern as well. These results are predictive: they show that the information is available before generation, not that the
model uses it.

Our contributions are:

- **A controlled design** extending ManyIFEval to ten instructions, in which position, count, companions and task
  can each be varied with everything else fixed (Section 3).
- **Forecasting beyond the prompt text:** the pre-generation hidden state forecasts per-instruction violations better
  than matched text-embedding baselines, in three models (pre-specified; Section 5.2).
- **Forecasting context-dependent change** under each controlled change (pre-specified), with the largest gaps for
  position and task (exploratory; Section 5.3).
- **An instruction-specific task effect** that the probe captures (exploratory, replicated on training pools;
  Section 5.4).

---

## Section brief

- **Objective.** By the end the reader knows the failure, why forecasting before generation matters, what is known,
  the open question, why it needs a controlled design and matched text baselines, what was found, and the
  contributions. Methods start on page 2–3.
- **Progression.** ¶1 the failure (one number pair); ¶2 why before generation (decided motivation: response and
  retry cost, deployed-system cost, no checker); ¶3 what is known and the open question, with the reason it matters
  (prompt-only prediction); ¶4 why existing prompts cannot answer it, and what we built; ¶5 what we found, with the
  claim boundary; contributions.
- **Deferred.** Related-work detail (Section 2), design construction (Section 3, Figure 1), statistics.

## Claim and citation check

| Statement | Source |
|---|---|
| Compliance falls as instructions accumulate | harada2025instructions, jaroslawicz2025many (abstracts) |
| 74–87% → under 4% (all followed, k = 1 → 10) | `results/k10_paper/test/tables/failure_by_k.csv` (74.3–86.8 → 0.1–3.8) |
| Practical cost of failing to keep constraints in long-context / agentic systems | robinette2026repeatedly (body, NEED.pdf), wang2026compaction (abstract partly: constraints dropped during compaction) |
| Programmatically verifiable instructions | zhou2023ifeval (abstract) |
| Compliance depends on count, order, type | harada2025instructions, zeng2025order, purpura2026mosaic (abstracts) |
| Probes on the post-prompt state predict single-instruction compliance | heo2025know (body) |
| Pre-generation activations predict behaviours and success rates | ashok2025predict (abstract), lugoloobi2026encode (abstract) |
| Frozen prompt embedding predicts expected outcomes | hasanaliyev2026expected (body, NEED.pdf) |
| ManyIFEval's own prompts confound count, order, identity | `pilots/results_page_v2/METHODS_EXPLAINED.md` §0.5 (the k-th instruction is always appended last) |
| Within-type 12–18% fewer mis-ranked pairs | `pilots/results_page_v2/tables/auroc_within_type_gain.csv` (17.5 / 12.3 / 15.5%) |
| Task: 2–8% vs 15–26% | `pilots/results_page_v2/tables/encompassing_test.csv` (task, type_risk) |
| Task effect instruction-specific; probe captures it | `comp_varsplit_test.csv`; `pilots/k10_task_extras/tables/partB_task_edge_test.csv` |

## Review notes

- Newcomer pass: no project labels; "probe" and "text baseline" introduced in ¶4 before ¶5 uses them; B1/B2/H2
  names are left to Section 4 (the introduction does not need them).
- Reviewer pass: the gap is stated as an open question, not as others' failure; prior work credited for what it
  did (Heo et al.: single instruction; prompt-only prediction exists). No "first" or "novel". "Same heads,
  structural features and tuning", not "identical". The claim boundary (predictive, not use) is in ¶5. The
  exploratory status of contribution 4 is stated.
- Motivation follows the decided reframing; no claim that post-hoc checking is unreliable here; reordering and
  routing appear only as what a forecast *would* allow (the paper makes no claim about uses).
- Earlier pairing of `ruan2026doomed` with "the action may already have been taken" was dropped: that paper is about
  predicting agent failure, not about irreversible actions. Use it in Related Work only (as now).
- draft_check: no style flags; 11 citation keys, all in refs.bib; ≈ 730 words (≈ 1.1 pages with the contribution list).
