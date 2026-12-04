# Paper strategy — DRAFT v3 (from Nicky's abstract and story page; decisions of 2026-12-02 recorded)

Sources: Nicky's draft abstract (2026-12-02) and the annotated story page
(`~/Documents/Paper Placement Audit.md` = https://claude.ai/artifact/Mc9owuKyy5ACHRu2ZF4A4Q). Evidence scope: K10
only (`paper/PAPER_STATUS.md`). Numbers are Llama / Gemma-2B / Gemma-9B on the 22 test pools; ✓ = checked against
the saved table on 2026-12-02. **[decided]** = Nicky's decision; **[open]** = still to settle.

## 1. Purpose of the paper [decided]

The paper lays the foundation for probing in instruction following: it shows that a model's pre-generation hidden
state carries information, beyond the prompt text, about which instructions it will break, and that this holds
under controlled changes to the prompt. It does not try to solve the failure (e.g. by choosing orders, rewriting
prompts or routing); that was out of reach in the time available. Uses are motivation and future work, not claims.

## 2. Question and answer

**Question.** When a model is given a task with several simple instructions, can we tell before it generates
anything which instructions it will break, and does its own state at the end of the prompt tell us more than the
prompt text does?

**Answer.** Yes, in part. A logistic probe per instruction type on the final-prompt-token hidden state (H2) ranks
violations better than matched regressions on frozen text embeddings of the prompt and instruction (B2), in every
model, and better predicts how violation risk shifts when an instruction's position, the number of instructions, a
companion instruction or the task changes. The gap is largest for position and task, the two factors whose effects
the text reveals least (corrected 2026-12-03: for Gemma-2B the position gap exceeds the task gap). The task is the
largest factor and acts mostly in an instruction-specific way.

## 3. Narrative spine (the abstract's order) [decided]

1. **The failure.** Compliance with every instruction collapses as instructions accumulate, and the collapse is
   per-instruction risks multiplying (N2).
2. **Why forecast before generation.** The cost of a violation found afterwards is the full response and the retry,
   actions in agentic settings may already have been taken, and most real instructions have no automatic checker.
   The verifiable instructions here are what make the forecast measurable.
3. **The predictor.** H2 vs B2; better ranking of violated vs followed outcomes in every model.
4. **The design as a test.** Position, count, companions and task varied one at a time; H2 better predicts the risk
   shift under all four.
5. **The task as the sharpest case.** Largest factor; mostly instruction-specific; H2 captures the
   instruction-specific pattern and the overall shift.
6. **Conclusion.** A foundation: hidden states carry usable, context-dependent information about instruction
   failure before generation.

**[decided 2026-12-02] Role of the descriptive factor results: lean.** Position, count and companion results get one
short subsection: Table 2 (size per factor and how many instruction types show it) and one figure, plus one sentence
each (last slot riskiest; cost per added instruction; companion swap size). Their own figures (position,
adding an instruction, companion pairs) and per-type tables go to the appendix. Task gets the full treatment
(Figure 5). The sizes figure is paired with how much of each factor's shifts B2 and H2 explain (`paper/FIGURE_PLAN.md`).

## 4. Contributions (proposed)

1. **A controlled multi-instruction design.** ManyIFEval extended to ten instructions per prompt, with instruction
   pools shared across three tasks and balanced subsets and orders, so position, count, companions and task can each
   be varied with everything else fixed (three open-weight models, 5 verified responses per prompt).
2. **Pre-generation forecasting beyond the text.** A hidden-state probe ranks per-instruction violations better than
   matched text-embedding baselines on held-out tasks, in every model (pre-specified).
3. **Forecasting context-dependent change.** The probe better predicts how violation risk shifts under each of the
   four controlled changes (pre-specified), with the largest gaps for position and task (exploratory).
4. **The task effect is instruction-specific, and the probe captures it** (exploratory, replicated on training
   pools).

## 5. Prioritised findings

| Tier | Finding | Status | Evidence |
|---|---|---|---|
| Headline | All-followed collapses with k | descriptive | 84.2→1.5 / 74.3→0.1 / 86.8→3.8% ✓ `results/k10_paper/test/tables/failure_by_k.csv` |
| Headline | H2 ranks violations better than B2 | pre-specified | within-type mis-ranked pairs −17.5 / −12.3 / −15.5% (pooled −18.2 / −13.9 / −20.9%); NLL −0.033 / −0.032 / −0.035 ✓ `eval1_a1_metrics.csv`, `eval1_contrasts.csv`, within-type AUROC (story page) |
| Headline | H2 predicts risk shifts better than B2 under all four changes | pre-specified | Δ-MSE > 0 in 12/12 cells ✓ `eval2_*_skill.csv` |
| Headline | Task: text explains little of the shift, the probe several times more | exploratory, train-replicated | same type and B2-predicted risk: B2 7.5 / 4.6 / 2.0% → H2 26.0 / 15.1 / 20.1%; train 3.3 / 4.3 / 4.5 → 18.3 / 16.3 / 18.6% ✓ `pilots/results_page_v2/tables/encompassing_{test,train}.csv` (control `type_risk`) |
| Headline | Task effect is instruction-specific | exploratory, train-replicated | interaction SD 18.9 / 22.0 / 21.1 vs shared 8.2 / 9.8 / 8.2 pts, k ≥ 3 ✓ `comp_varsplit_*.csv` |
| Headline | H2 predicts both the instruction-specific and the shared part | exploratory, train-replicated | noise-free error removed 21.6 / 13.8 / 18.9% and 21.2 / 10.8 / 15.4% (story page) |
| Support | Failures near-independent within a response | exploratory | variance ratio 1.04 / 0.99 / 1.01 (story page) |
| Support | Gain is not type identity, base rate or calibration | exploratory | within-type AUROC, macro NLL, recalibration (story page) |
| Support | Gains sit where the factor acts; modest for adding an instruction | exploratory | story page |
| Support | Factor sizes; +1.8 / 2.4 / 1.4 pts per added instruction | sizes pre-specified | Table 2 (story-page Table 1) |
| Support | Last slot is riskiest (+1.7 / +2.1 / +1.3 pts) | exploratory, train-replicated | ✓ `sig_position_last_mid_test.csv` |
| Cut [decided 2026-12-03] | Choosing a lower-risk order with the probe | exploratory | not in the paper; reordering mentioned at most as future work |
| Appendix candidates | Arrangement beyond the slot, companion pair effects, append shape, awkwardness, task families, per-type tables | exploratory | story page |

## 6. Claim boundaries [decided unless marked]

- Predictive, incremental information only; no claim that the model uses this state or "knows" its failures.
- The baseline is described concretely (frozen text embeddings of prompt and instruction, same heads); "strong"
  only where shown.
- Name the probe: H2 (and B2 → B2+H). H1 is worse than B1 for Gemma-2B on adding an instruction and on companions,
  and the paper says so.
- Three open models, one decoding setting, ManyIFEval's 15 instruction types and tasks.
- No claim about why a task affects an instruction; no claims about uses the paper does not test.

## 7. Decisions of 2026-12-02

| # | Issue | Decision |
|---|---|---|
| 1 | Motivation | Reframe: cost of the response and retry, irreversible agentic actions, most instructions have no checker. Do not claim post-hoc checking is unreliable here. |
| 2 | Citations in the abstract | None (NeurIPS style); the motivating citations move to the introduction and are verified there. "Zeng et al., 2024" to be identified then. |
| 3 | Ranking headline | Within-type figure (12–18%). |
| 4 | Exploratory numbers | Use the controlled, train-replicated task figures (2–8% vs 15–26%); status stated in the body. |
| 5 | "Probes" | Name the probe (H2). |
| 6 | Order choice | Not part of the paper's claims (foundation paper). |
| 7 | Terminology | "instruction" / "instruction type" throughout paper and figures; B1, B2, H1, H2 unchanged. |
| 8 | Story-page interaction number | Use 18.9 / 22.0 / 21.1 (k ≥ 3, computed table), as in Figure 5. |
| — | Wording | Retitle Figure 6 (no "strong"); remove "the probe knows how much harder a task is". |

## 8. Abstract — working draft (trimmed 2026-12-03; revised after the full review: position-and-task gap, exploratory label; ≈ 255 words; every number ✓ against its table)

> Large language models often fail to follow several simple instructions at once. We extend ManyIFEval to ten instructions per prompt, each a formatting or content constraint on a writing task (e.g., a word limit, a required keyword, no commas). Across three open-weight models, responses that satisfy every instruction fall from 74–87% with one instruction to under 4% with ten. Checking after generation costs a full response and a retry, may come too late in agentic settings, and is impossible for instructions without an automatic checker. To forecast violations before generation, we fit one logistic probe per instruction type on the hidden state at the final prompt token and compare it with matched regressions on frozen text embeddings of the prompt and instruction. On held-out tasks, the probe mis-ranks 12–18% fewer violated–followed pairs of the same instruction type, in every model. Our design varies instruction position, count, companions and task one at a time, and the probe better predicts the shift in violation risk under all four. In exploratory analyses replicated on training data, the gap is largest for position and task, whose effects the text reveals least. Among instructions of the same type and predicted risk, the text baseline explains 0.3–1.4% and 2–8% of the noise-free variation in these shifts, the probe 12–14% and 15–26%. The task, the strongest factor, acts mostly in an instruction-specific way, and the probe captures that pattern, not only a task's overall shift. Pre-generation hidden states thus carry information beyond the prompt text about which instructions a model will fail in a given context.

## 9. Still open

Venue and contribution type. Outline decisions are in `paper/PAPER_OUTLINE.md`.
