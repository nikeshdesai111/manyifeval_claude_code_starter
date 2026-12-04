# Section 5 — draft v1 (2026-12-03)

Writing mode, against `paper/PAPER_OUTLINE.md` v2 (§5, ≈ 3.6 pages with exhibits) and `PAPER_STRATEGY.md` v3.
Numbers are Llama-3.1-8B, Gemma-2-2B and Gemma-2-9B in that order, on the 22 test pools unless stated. Every number
is in the claim ledger at the end with its table. Exhibits: Figure 2 (failure), Table 1 (predictor levels), Table 2
(factor sizes), Figure 3 (sizes paired with predictability), Figure 4 (task).

---

## 5 Results

### 5.1 Compliance collapses as instructions accumulate

On the test pools, the per-instruction violation rate rises from 15.8% with one instruction to 29.6% with ten for
Llama, from 25.7% to 45.9% for Gemma-2B and from 13.2% to 25.9% for Gemma-9B (Figure 1A). Because every instruction
appears at every $k$ in the test pools, this compares the same instructions surrounded by more companions. The
share of responses that satisfy every instruction falls much faster, from 84.2%, 74.3% and 86.8% to 1.5%, 0.1% and
3.8%.

Is this collapse a phenomenon of its own, with some responses failing wholesale? Given the prompt, an
instruction's failure within a response is close to independent of the others. The variance of the number of instructions a response breaks is 1.04, 0.99 and 1.01
times its value under independence, and the observed all-followed share matches the product of per-instruction
rates to within 0.14 points (Figure 1B; exploratory, the same on the training pools). Because failures are nearly
independent, the all-followed rate behaves like any all-correct metric: it decays as the product of the
per-instruction risks \citep{schaeffer2023mirage}. The quantity worth
forecasting is therefore each instruction's risk in its prompt.

### 5.2 The probe ranks violations better than the text baselines

Table 1 gives each predictor's test NLL and AUROC. Structure alone (the per-type heads with $k$, slot and the
companion types) reaches AUROC 0.785–0.799, the text baseline B2 0.844–0.852, and the hidden-state probe H2 0.866–0.879. In
the pre-specified primary comparisons, replacing the prompt embedding with the hidden state lowers NLL in every
model: B2 → H2 by 0.033, 0.032 and 0.035 nats per outcome (95% intervals 0.026–0.041, 0.026–0.039 and
0.025–0.046), and B1 → H1 by 0.051, 0.044 and 0.055. Adding the hidden state to the text baseline helps by similar
amounts (B2 → B2+H: 0.025, 0.031 and 0.032). All six primary contrasts remain significant after Holm adjustment.

Pooled AUROC partly rewards knowing which instruction types are often broken. Within each type, every predictor
scores lower, but H2's advantage over B2 grows (0.054, 0.037 and 0.050 against 0.027, 0.022 and 0.032 pooled): H2
mis-ranks 17.5%, 12.3% and 15.5% fewer violated–followed pairs of the same type. The NLL gains survive weighting
types equally and recalibrating every predictor on training-pool predictions, so they reflect ranking rather than
calibration (exploratory; Appendix D).

### 5.3 Four factors move an instruction's risk, and the probe tracks the shifts

How much does each controlled change move a target instruction's violation probability (Figure \ref{fig:apx-sizes})? The task
matters most: attaching the same ordered instructions to another task moves a target's risk by a median of 24.9,
32.1 and 27.6 points across instruction types (noise-adjusted RMS). The effect is detectable for 12, 13 and 12 of
the 15 types (jackknife-t interval above zero after Benjamini–Hochberg across types and models).
Swapping one companion moves it by 13.9, 18.3 and 14.2 points (12, 14 and 14 types), and moving the target within
the list by 6.7, 10.5 and 7.6 points (11, 12 and 10 types). Each added instruction raises the risk of those already
present, by 1.8, 2.4 and 1.4 points on average (exploratory, position-balanced measure; Appendix E). In all three models, an instruction
placed last is more likely to be broken than the same instruction in the middle slots, by 1.7, 2.1 and 1.3 points
averaged over $k = 3$–$10$ (exploratory; 1.2, 1.9 and 0.7 on the training pools). Its per-type effects are larger
and can reverse between models (Appendix E). The factors thus change risk by different amounts for different
instructions, which a forecast must capture prompt by prompt.

In the pre-specified evaluation, H2 predicts the change in a target's risk more accurately than B2 for all four
contrasts in all three models (Δ-MSE positive in 12 of 12 cells; Appendix D), and so does adding the hidden state to
B2. Without the instruction embedding the picture is less uniform: H1 is worse than B1 for Gemma-2B when an
instruction is added or a companion is swapped. Figure 3 shows how much of each factor's noise-free
variation each predictor explains, under the control of Section 4.4. The
text baseline explains almost none of the position shifts (0.3–1.4%), where H2 explains 12–14%. For an added
instruction and a swapped companion, the baseline already explains 12–28% and H2 adds 4 to 10 points. The task's
gap is similar or larger (Section 5.4): position and task, the two factors whose shifts the text reveals least,
show the largest gains in every model. All these shares are exploratory and similar on the training pools.

Where the gain is modest, it is concentrated where the factor acts: for companion swaps, H2 removes 16–19% of
B2's noise-free error on strongly interacting pairs (chosen on the training pools) and is slightly worse than B2 on
weak pairs (Appendix E).

### 5.4 The task effect is instruction-specific, and the probe captures it

Under its pool's three tasks, with the same ordered companions, half of all exact instructions move by at least
12, 15 and 10 points between their best and worst task, and 12%, 21% and 19% by 40 points or more (Figure 4A).

Does a task shift every instruction of the prompt by the same amount, or does it hurt some instructions and
not others? For each pool and instruction list we arrange the violation rates in a table of three tasks by $k$
instructions and subtract each task's average and each instruction's average. What remains is how much more a task
hurts one instruction than another; it would be zero if each task shifted all instructions of the list by the same amount. After removing
the sampling noise of five responses, this instruction-specific part varies across tasks with a standard deviation
of 18.9, 22.0 and 21.1 points ($k \ge 3$), against 8.2, 9.8 and 8.2 points for the part shared by all instructions
of the list (Figure 4B). It is nearly as large as the variation of a single instruction across tasks (19.1, 22.1
and 20.9 points). The pattern is the same on the training pools (exploratory): in these data, a single score per task cannot describe
how tasks change instruction risk.

The hidden state captures this pattern. On the instruction-specific part, H2 removes 21.6%, 13.8% and 18.9% of
B2's noise-free error, and on the shared part 21.2%, 10.8% and 15.4% (all intervals above zero; similar on the
training pools; exploratory; Figure 4C). Among task swaps of the same instruction type and predicted risk, B2 explains 2.0–7.5%
of the noise-free variation in the shift and H2 15–26% (Figure 3); with position, this is one of the two largest gaps
of the four factors.

What makes the task predictable from the hidden state? One candidate is awkwardness: an instruction is awkward for
a task when following it is far from what the model writes for that task anyway, measured on 20 responses per task
written without instructions. Measured on the model's own responses, adding awkwardness to both predictors accounts
for 16%, 25% and 16% of H2's advantage on the instruction-specific part (interval above zero for Llama only);
measured on the other two models' responses, it accounts for 17%, 25% and 31% (exploratory; Appendix F). Most of
the advantage remains unexplained, and quotation, which carries much of it, is not covered by the measure.

---

## Section brief

- **Objective.** Deliver the abstract's claims in its order: (1) the failure and why per-instruction risk is the
  target; (2) H2 ranks violations better than text (pre-specified); (3) all four factors move risk and H2 tracks the
  shifts (pre-specified), gap largest for task; (4) the task effect is instruction-specific and H2 captures it.
- **Reader enters** knowing the design, predictors, both evaluations and status labels (Sections 3–4).
- **Progression.** 5.1 ends on "forecast each instruction's risk" → 5.2 answers "can it be forecast, beyond text?"
  → 5.3 "does that hold when the prompt changes, and how much does each factor matter?" → 5.4 "what is the task
  doing, and does the probe get it?".
- **Deferred.** Per-type and per-k tables, the append shape test, companion pair effects, position matched pairs and
  arrangement beyond the slot, family results, full Evaluation 2 table, awkwardness method (Appendices D–F).

## Claim ledger (all values read from the tables on 2026-12-03)

| Claim | Values | Source |
|---|---|---|
| Violation and all-followed, k = 1 and 10 | 15.8→29.6, 25.7→45.9, 13.2→25.9; 84.2/74.3/86.8 → 1.5/0.1/3.8 | `results/k10_paper/test/tables/failure_by_k.csv` |
| Independence: variance ratio; obs − pred | 1.040, 0.989, 1.009; +0.14, +0.00, +0.03 pts (train 1.040, 0.986, 0.986; +0.22, −0.00, −0.07) | `pilots/results_page_v2/tables/n2_clustering_{test,train}.csv` |
| AUROC levels | structure 0.799/0.785/0.791; B2 0.852/0.844/0.845; H2 0.879/0.866/0.878 | `results/k10_paper/test/tables/eval1_a1_metrics.csv` |
| NLL gains (#2, #1, #6) with intervals | B2→H2 0.033 [0.026, 0.041], 0.032 [0.026, 0.039], 0.035 [0.025, 0.046]; B1→H1 0.051/0.044/0.055; B2→B2+H 0.025/0.031/0.032 | `eval1_contrasts.csv` |
| Holm on six primary contrasts | all survive; largest adjusted p 1.4e-4 (Gemma-2B B1→H1) | recomputed 2026-12-03 from the jackknife-t p-values in `pilots/results_page_v2/tables/comp_multiplicity.csv` over the six reported contrasts (that file's own Holm column used the older family including attention) |
| Within-type AUROC | H2 0.746/0.737/0.732; B2 0.692/0.700/0.683; gain 0.054/0.037/0.050; pooled gain 0.027/0.022/0.032 | `pilots/results_page_v2/tables/auroc_within_type_gain.csv`; `eval1_contrasts.csv` |
| Within-type mis-ranked pairs | −17.5/−12.3/−15.5% | computed from the within-type AUROCs above |
| Macro and recalibrated NLL (#2) | 0.030/0.024/0.035; 0.032/0.032/0.036 | `comp_eval1_extra_test.csv` |
| Factor sizes and type counts | task 24.9/32.1/27.6 (12/13/12); companion 13.9/18.3/14.2 (12/14/14); position 6.7/10.5/7.6 (11/12/10) | `comp_sizes_test.csv` (median of rms_pp; q_bh < 0.05) |
| Cost per added instruction | 1.76/2.38/1.44 | `append_trend_shape_test.csv` (mean_cost_a) |
| Last − middle | 1.71/2.07/1.30; train 1.23/1.93/0.70 | `sig_position_last_mid_{test,train}.csv` |
| Evaluation 2, #2 positive 12/12; H1 < B1 for Gemma-2B on append and companion | — | `results/k10_paper/test/tables/eval2_*_skill.csv` |
| R²_true (type × cell × B2-predicted risk) | position B2 0.3/1.2/1.4 → H2 13.1/12.4/13.6; append 21.9/12.5/19.2 → 30.5/17.0/29.4; companion 28.4/19.7/11.6 → 34.9/26.7/20.0; task 7.5/4.6/2.0 → 26.0/15.1/20.1 (train similar) | `encompassing_{test,train}.csv` (control type_risk) |
| Append with added type fixed | H2 8.1/1.4/1.7% | `encompassing_test.csv` (append, control strict) |
| Companion strong / weak | 15.8/15.7/19.0; −3.6/−4.4/−2.6 | `comp_errorcut_test.csv` |
| Task spread of exact instructions | median 12.3/14.8/9.7 pts; ≥ 40 pts 12.3/21.4/18.6% | `D_task_dots_summary.csv` |
| Interaction vs shared vs single instruction | 18.9/22.0/21.1; 8.2/9.8/8.2; 19.1/22.1/20.9 (k ≥ 3) | `comp_varsplit_{test,train}.csv` |
| H2 error removed: specific; shared | 21.6/13.8/18.9; 21.2/10.8/15.4 (train 16.7/14.0/16.4; 17.7/12.5/15.0) | `pilots/k10_task_extras/tables/partB_task_edge_{test,train}.csv` |
| Awkwardness overlap: primary; cross-model | 15.6/25.2/16.2; 16.8/24.6/30.8 (cross excludes 0 in all) | `awk_overlap_test.csv` |

## Review notes

Newcomer pass:
- Each subsection opens with the question it answers and ends on the reason for the next one.
- Double-centring is explained in words (subtract each task's and each instruction's average) with what a zero
  would mean, before any number; the formula stays in the appendix.

Reviewer pass:
- Pre-specified results lead each subsection (5.2, the Evaluation 2 sentence in 5.3); every exploratory claim is
  labelled and has its training-pool replication.
- The H1 caveat for Gemma-2B sits in the paragraph that reports the comparison.
- "Probe" always means H2; no "knows"; "captures this pattern" is predictive.
- The weak-pair result (H2 slightly worse) and the awkwardness intervals that include zero are reported, not hidden.

Points for Nicky:
1. **Length.** About 1,300 words of text; with five exhibits this is ≈ 3.4–3.6 pages, within the outline.
2. **Holm statement** checked: recomputed over the six reported contrasts (two comparisons × three models), all
   survive. The saved table's own Holm column used the older primary family that included attention; the paper's
   appendix should report the recomputed values.
3. **Not in the text** (outline allowed one clause): the uneven NLL gain by type (letter frequency, quotation). It
   has no saved table I could find; add it if you want it and I will locate the source.
4. **Table 1 and Table 2 layouts** are still open in the figure plan; the text assumes Table 1 carries NLL and AUROC for
   structure only, B1, B2, H1, H2. Table 2 (factor sizes) was removed on 2026-12-03 to meet the page limit; its values are
   in the 5.3 prose and Figure 3.
