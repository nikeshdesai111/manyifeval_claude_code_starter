# Paper placement audit and writing brief (results page, 2026-12-02)

Source: the 10-rule ManyIFEval results page (https://claude.ai/artifact/3ivGJVSs7uo7u9SKV6v5rH). Every content block was read and assigned to the main paper (figure, table, or stated in the text), the appendix, or nothing. Block ids (B001 …, rows B004r02 …) match the annotated page (https://claude.ai/artifact/Mc9owuKyy5ACHRu2ZF4A4Q).

Conventions:
- Every number triplet is Llama-3.1-8B / Gemma-2-2B / Gemma-2-9B.
- Test results are on the 22 held-out test pools; 'train' means the 50 training pools (replication).
- pts = percentage points of violation probability.
- Predictors: B1 = S + P, B2 = S + P + R (text baselines); H1 = S + H, H2 = S + R + H (hidden-state probes); S = structure (k, slot, rule type), P = prompt embedding, R = rule embedding, H = final prompt-token hidden state. Comparisons #1 B1 → H1 and #2 B2 → H2 are primary, #5 B1 → B1+H and #6 B2 → B2+H secondary.
- Status: pre-specified (fixed before any test outcome was read), exploratory (chosen after unblinding, spec hashed before the run, replicated on train), descriptive (no test).
- Figure and table labels come from paper_figures_v2/figure_registry.py; files are paper_figures_v2/outputs/<stem>.pdf. Placement is a proposal; FIGURE_PLAN.md decides.
- Every number in this brief was checked against the results page (verify_numbers.py).

## Counts

| | Blocks | Rows |
|---|---|---|
| MAIN fig | 7 | 0 |
| MAIN table | 2 | 1 |
| MAIN text | 37 | 33 |
| APPENDIX | 75 | 13 |
| CUT | 22 | 11 |

## Main-text exhibits, in paper order

| Label | Content | Card | File stem |
|---|---|---|---|
| Figure 1 | Design | Design | design |
| Figure 2 | More rules, more violations | Failure vs k | failure |
| Figure 3 | How much each change moves a rule's risk | Verdict | factor_sizes |
| Figure 4 | The last rule is the riskiest | A Position | position |
| Figure 5 | The task changes which rules break | D Task | task |
| Figure 6 | The hidden state beats strong text baselines | Predictors | predictors |
| Figure 7 | Choosing the rule order with the probe | N1 Order choice | order_choice |
| Table 1 | The four tested effects: size and how many rule types show one | Verdict | — |
| Table 2 | Predictor performance: NLL and AUROC per predictor and model | Predictors | — |

## Appendix figures

| Label | Content | Card | File stem |
|---|---|---|---|
| Figure A1 | Last minus middle by rule type and k | A Position | last_mid_type_k |
| Figure A2 | Slot profiles at every k | A Position | slot_profiles |
| Figure A3 | Order matters beyond the rule's own slot | N3 Arrangement | ordering_beyond_slot |
| Figure A4 | Strict-prefix append curve | B Increasing k | strict_curve |
| Figure A5 | Every added rule raises the others' risk | B Increasing k | increasing_k |
| Figure A6 | Companions that matter in every model | C Companion | companions |
| Figure A7 | Companion effects, every cell | C Companion | companion_heatmaps |
| Figure A8 | Task families | D Task | task_families |
| Figure A9 | Where H2 beats B2 | Predictors | where_probe_wins |

## What to write, by paper section

### Abstract and introduction

- [MAIN text] Headline numbers for the abstract: per-rule violation rises from 1 to 10 rules, 16% → 30% / 26% → 46% / 13% → 26%, and responses that follow every rule fall 84% → 1.5% / 74% → 0.1% / 87% → 3.8% (Llama / Gemma-2B / Gemma-9B; 22 held-out test pools, 5 responses per prompt, official verifiers). The page's status definitions (pre-specified = fixed in the frozen test pre-specification before any test outcome was read; exploratory = chosen after the test set was opened, specification hashed before the run, replicated on the 50 training pools; descriptive = no test) go in Setup and methods. (HERO)
- [MAIN text] Motivation: checking after generation and regenerating is expensive (the whole response is written first, some checks need a second model call, the retry can fail again); knowing in advance which rules are at risk would allow reordering or restating them, splitting the request, routing to a stronger model or checking only where needed. Research question: does the model's hidden state at the end of the prompt predict which rules will be followed, beyond the visible factors and a strong text encoder? (B022)

### Setup and methods

- [MAIN text] Define the effect size once: noise-adjusted RMS change in violation probability in percentage points (binomial sampling noise removed; for position, the variation between orderings that put the rule in the same slot is also removed), summarised as the median over the 15 rule types. Limitation to state: with 22 test pools an RMS of about 1–2 pts cannot be told from zero. (B003)
- [MAIN fig] Figure 1 (design): pool, prompt, five responses and verifiers; the four matched contrasts; the four predictors; the train/test split. (B009)
- [MAIN text] Decoding in one sentence: temperature 0.6, top-p 0.9, 5 responses per prompt, the same for all three models (Llama's official defaults; Gemma has none). Truncation in one sentence: 0.45% / 0.34% / 0.01% of test responses hit the 2,048-token limit and excluding them changes no result; the details go to the appendix. (B017)
- [MAIN text] Each factor is measured on matched prompt pairs that differ in exactly one controlled way; effects in percentage points of violation probability; paired 95% intervals from resampling the 22 test pools; matches built from prompt metadata before any outcome was read. (B023)
- [MAIN text] Position contrast (also in the Figure 1 caption): fixed = task, k, target rule and the set of companion rules; varies = the order only; a slot's risk averages the orderings that put the target there. The test counts (337,260 contexts; 4,561,920 slot-pair contrasts per model) go to the appendix data table. (B025)
- [MAIN text] Slot definitions: last = slot k; middle = mean of slots 2 to k−1; first = slot 1; needs k ≥ 3. (B030)
- [MAIN text] Adding-a-rule contrast (also in the Figure 1 caption): fixed = task and the exact ordered prefix of k rules; varies = one rule appended; the new rule itself is not scored. Test counts go to the appendix data table. (B067)
- [MAIN text] Companion contrast (also in the Figure 1 caption): fixed = task, k, target rule, its slot and every other slot; varies = exactly one companion rule, before or after the target. Test counts go to the appendix data table. (B090)
- [MAIN text] Task contrast (also in the Figure 1 caption): fixed = the exact ordered rule configuration; varies = the task text (three tasks per pool, from three different families). Test counts go to the appendix data table. (B114)
- [MAIN text] Multiplicity statement: intervals are paired pool-bootstrap 95% intervals (10,000 draws), read pointwise as pre-specified; as a sensitivity check all 6 primary NLL contrasts (#1, #2 × 3 models) survive Holm and all 12 contrasts shown survive BH. Can also sit in the Table 2 caption. (B158)
- [MAIN text] Every predictor was selected and frozen on the 50 training pools before the test set was scored; the pre-specification hashes match. (B204r01)
- [MAIN text] Bold or coloured cells in per-k, per-type and Evaluation 2 tables are pointwise 95% intervals; Holm and BH are applied only where stated. (B204r08)

### Results: violations grow with k

- [MAIN text] Overall violation rate 22.0% / 37.8% / 21.0% (Llama / Gemma-2B / Gemma-9B). Design point: on the test pools every rule appears at every k, so the comparison is the same rules with more neighbours. (B013)
- [MAIN text] Quote k = 1: violation 15.8% / 25.7% / 13.2%; all followed 84.2% / 74.3% / 86.8%. (B015r01)
- [MAIN text] Quote k = 10: violation 29.6% / 45.9% / 25.9%; all followed 1.5% / 0.1% / 3.8%. (B015r10)
- [MAIN fig] Figure 2 (failure). Panels A (violation by k) and B (all-followed vs the independence prediction) carry the claim; panel C (per-type change, k = 1 → 10) can move to the appendix if space is short. (B016)
- [MAIN text] Name in the text: quotation is worse among 10 rules in all three models (+70 / +64 / +34 pts). (B019r05)
- [MAIN text] Name in the text: number placeholders is worse among 10 in all three models (+23 / +44 / +45 pts). (B019r07)
- [MAIN text] Failures within a response are close to independent: the variance of the number of rules broken across a prompt's 5 responses is 1.04 / 0.99 / 1.01 times what independence predicts, and the share of responses that follow every rule matches the independence prediction within 0.14 / 0.00 / 0.03 pts (Llama / Gemma-2B / Gemma-9B). So the collapse of 'all rules followed' is the per-rule risks multiplying (Figure 2B). (B190)
- [MAIN text] Quoted: observed − predicted all-followed +0.14 / +0.00 / +0.03 pts. (B191r04)

### Results: what moves a rule's risk

- [MAIN table] Table 1, condensed: one row per tested change (position, adding a rule, companion, task) with two columns, size and the number of the 15 types with a size detectably above 0. Position 6.7 / 10.5 / 7.6 pts, 11 / 12 / 10 types; companion 13.9 / 18.3 / 14.2 pts, 12 / 14 / 14 types; task 24.9 / 32.1 / 27.6 pts, 12 / 13 / 12 types; adding a rule +1.8 / +2.4 / +1.4 pts per added rule, every step positive (Llama / Gemma-2B / Gemma-9B). The page's long 'Which rules' column becomes text in the factor paragraphs. Figure 3 shows the per-type sizes, so the table stays short. (B004)
- [MAIN table] Keep in Table 1: +1.8 / +2.4 / +1.4 pts per added rule, every step positive. (B004r02)
- [MAIN text] Closing sentence of the factor overview, nearly as written: the same rule's risk moves with the task, the neighbouring rules and, for some types, its slot, and the direction can flip between models (quotation), so a forecast has to be per rule and per prompt. It motivates the predictor section. (B005)
- [MAIN fig] Figure 3 (factor sizes): per-type position, companion and task sizes on one axis. The paper's central descriptive comparison. (B006)

### Results: position

- [MAIN fig] Figure 4 (position): slot profile at k = 10, last − middle by k with the pooled estimate, per-type last − middle. (B027)
- [MAIN text] Last − middle, pooled over k = 3–10: +1.7 / +2.1 / +1.3 pts (Llama / Gemma-2B / Gemma-9B; sign-flip permutation on pools, Holm across models, p < 0.001 / < 0.001 / = 0.001); training pools +1.2 / +1.9 / +0.7 pts (all p < 0.001); positive at every k from 3 to 10 in every model (24 of 24 intervals above 0). The first slot is model-specific: riskier than the middle for Llama and Gemma-9B on both splits, not for Gemma-2B. State that the contrast was chosen after the test set was opened and confirmed on the training pools. (B028)
- [MAIN text] Quoted (headline test): +1.71 / +2.07 / +1.30 pts. (B029r01)
- [MAIN text] Quoted (training-pool replication): +1.23 / +1.93 / +0.70 pts. (B029r02)
- [MAIN text] Quoted as one clause: first − middle +1.08 / −0.77 / +1.94 pts (first slot model-specific). (B029r03)
- [MAIN text] Heterogeneity, one or two sentences: per type (jackknife-t, BH across 45), significantly riskier last for 7 / 6 / 5 of 15 types and safer last for 3 / 1 / 1 (Llama / Gemma-2B / Gemma-9B); quotation flips direction (riskier last for Llama, much safer last for both Gemmas: −11.8 and −18.3 pts); the pooled effect survives dropping each model's largest type. The leave-two-out results and the training-pool caveat go to the appendix. (B033)
- [MAIN text] Only the count is needed, as words: last − middle is above 0 at every k from 3 to 10 in all three models. The count table itself is not needed. (B038)
- [MAIN text] Quoted with the matched-pairs check: β 1.01 / 1.06 / 0.94. (B058r02)
- [MAIN text] Design check, one sentence: on matched pairs where only the target moves and the other rules keep their order (k = 3–7), the observed last − first shift matches the ordering-averaged estimate (+1.3 vs +1.2, +3.1 vs +3.0, +0.3 vs +0.2 pts; Llama / Gemma-2B / Gemma-9B), so averaging over orderings does not bias the position estimates; H2 still beats B2 on these pairs (β 1.01 / 1.06 / 0.94). (B064)
- [MAIN text] Quoted: matched vs ordering-averaged last − first +1.3 vs +1.2, +3.1 vs +3.0, +0.3 vs +0.2 pts. (B065r02)
- [MAIN text] Order beyond the rule's own slot, one or two sentences: keeping the target in its slot and changing only the order of the other rules moves its risk by 13.3 / 16.5 / 16.5 pts, comparable to moving the rule itself (11.2 / 12.9 / 11.1 pts; comparable magnitudes, not a formal test, since the two are weighted differently); H2 explains 17% / 27% / 34% of this variation, B2 3% / 3% / 8% (Llama / Gemma-2B / Gemma-9B; Figure A3). (B184)

### Results: adding a rule

- [MAIN text] Adding a rule raises the violation risk of the rules already in the prompt at every step in every model, by about +1.8 / +2.4 / +1.4 pts per added rule (Llama / Gemma-2B / Gemma-9B; position-balanced measure, all 42 step × model × split intervals above 0). Why the old strict curve rose early (it averaged in the rule that lost the last-slot penalty) is appendix material. (B070)
- [MAIN text] Shape, one sentence: the cost per added rule grows with k for Llama (trend +0.20 pts per step, train +0.16) and shrinks for Gemma-2B (−0.14, train −0.25), both Holm-significant on both splits; no clear trend for Gemma-9B on test (−0.05, n.s.). The curvature is test-only and goes to the appendix. (B073)
- [MAIN text] Quoted: mean cost a = +1.76 / +2.38 / +1.44 pts per added rule. (B075r01)
- [MAIN text] Quoted: trend b = +0.20 / −0.14 / −0.05 pts per step (Llama and Gemma-2B Holm-significant on both splits). (B075r02)

### Results: companions

- [MAIN text] Swapping one companion moves the target's risk by about 14 / 18 / 14 pts (median noise-adjusted RMS; Llama / Gemma-2B / Gemma-9B), detectably above 0 for 12 / 14 / 14 of 15 types (shown in Figure 3). The before-vs-after side effect and the shrinkage with k are model-specific and go to the appendix. (B092)
- [MAIN text] Specific companions, one sentence with the example: in an additive model measured against the median companion, a title rule makes a quotation rule much more likely to break (+49.0 / +51.8 / +28.1 pts; Llama / Gemma-2B / Gemma-9B); it is one of 10 target–companion cells significant with the same sign in all three models (7 of them also on the training pools; Figure A6); one effect per companion explains 92% / 91% / 83% of the noise-free variation in pair shifts. The paragraph on earlier 'lowers' claims is history: cut. (B097)
- [MAIN text] Quoted: title → quotation +49.0 / +51.8 / +28.1 pts. (B098r01)

### Results: task

- [MAIN fig] Figure 5 (task): one unselected pool showing rules crossing across tasks, and the shared vs rule-specific task SD. Placed in the main text because the task × rule interaction is the clearest evidence that risk must be forecast per rule, and task is the largest factor. (B116)
- [MAIN text] Half of all exact rules move by at least 12 / 15 / 10 pts between their best and worst task, and 12% / 21% / 19% move by 40 pts or more (Llama / Gemma-2B / Gemma-9B; same rule configurations, only the task differs). (B117)
- [MAIN text] Task is the largest factor: about 25 / 32 / 28 pts (median noise-adjusted RMS change between two tasks; Llama / Gemma-2B / Gemma-9B), detectably above 0 for 12 / 13 / 12 of 15 types (Figure 3). One clause: task family explains little of it (Figure A8). (B119)
- [MAIN text] With Figure 5: the task × rule interaction (does a task change every rule's risk by the same amount?) has a noise-corrected size of 18.9 / 22.2 / 20.8 pts (Llama / Gemma-2B / Gemma-9B), as large as the task effect on a single rule (19.1 / 22.3 / 20.7); the part shared by all of a configuration's rules is only 8.2 / 9.8 / 8.2 pts (k ≥ 3) against 18.9 / 22.0 / 21.1 for the rule-specific part. So a single 'task difficulty' number cannot describe it. Note: these are SDs across tasks, about √2 smaller than the RMS change between two tasks in Table 1. (B128)
- [MAIN text] Quoted: interaction 18.9 / 22.2 / 20.8 pts. (B129r01)
- [MAIN text] Quoted: shared (main) task effect 8.2 / 9.8 / 8.2 pts (k ≥ 3). (B129r05)
- [MAIN text] Quoted as the scale: task effect on a single rule 19.1 / 22.3 / 20.7 pts. (B129r06)

### Results: predicting violations

- [MAIN text] Position in one sentence: with B2's predicted shift in the same regression and only moves of the same rule type, k, slot pair and predicted risk compared, H2's weight is 0.96 / 1.03 / 0.89 (Llama / Gemma-2B / Gemma-9B; train-confirmed), and the gain is not the last slot: on slot pairs without the last slot H2 removes 17.5% / 19.5% / 18.9% of B2's noise-free error (shown in Figure 6C and Figure A9). (B057)
- [MAIN text] Quoted: β 0.96 / 1.03 / 0.89 (also Figure 6C). (B058r01)
- [MAIN text] Adding a rule, one honest sentence: H2's advantage is real but modest, removing 12.8% / 6.8% / 14.1% of B2's noise-free error on the other rules (Llama / Gemma-2B / Gemma-9B); holding the added rule's type fixed leaves little to explain (H2 explains 8% / 1% / 2%), so much of what is predictable here is visible in the text. (B083)
- [MAIN text] Companions, one sentence: H2's gain is concentrated in pairs that interact (on swaps involving a strong pair H2 removes 15.8% / 15.7% / 19.0% of B2's noise-free error; on swaps involving only weak pairs it is slightly worse than B2, −3.6% / −4.4% / −2.6%; Llama / Gemma-2B / Gemma-9B). Strong pairs were chosen on the training pools. (B103)
- [MAIN text] Quoted: weak-only pairs −3.6% / −4.4% / −2.6% (H2 slightly worse than B2). (B107r02)
- [MAIN text] Quoted if space allows: strong − weak +19.4 / +20.0 / +21.6 pts of error removed. (B107r03)
- [MAIN text] Task, one sentence: H2 predicts which tasks hurt which rules, removing 21.6% / 13.8% / 18.9% of B2's noise-free error on the task × rule interaction (k ≥ 3; Llama / Gemma-2B / Gemma-9B; train-confirmed). It links the predictor to the strongest descriptive finding. (B133)
- [MAIN text] Quoted: interaction error removed 21.6% / 13.8% / 18.9%. (B137r05)
- [MAIN text] Awkwardness, one or two sentences after the task sentence: a rule is awkward for a task when following it is far from what the model writes for that task anyway (measured from 20 rule-free responses per task). Adding awkwardness to both predictors removes 16% / 25% / 16% of the probe's advantage on the task × rule interaction (Llama / Gemma-2B / Gemma-9B), 17% / 25% / 31% when awkwardness is measured from the other two models (the only version whose interval excludes 0 in all three models). So awkwardness accounts for a modest part of the probe's task edge; most of it is something else, and quotation is not covered by the measure. Exploratory. Do not quote the pre-registered 41% / 71% / 36% as the share explained (it also counts awkwardness's own predictive value). (B141)
- [MAIN text] Quoted: overlap share, all types, 16% / 25% / 16%. (B142r01)
- [MAIN text] Quoted: overlap share with awkwardness from the other two models, 17% / 25% / 31% (interval above 0 in all three models). (B142r03)
- [MAIN text] Task, one sentence after the interaction sentence: a task changes a rule's risk in two ways, being harder for every rule (the part shared by all rules) and hurting some rules more than others (the rule-specific part); the probe removes about as much of the baseline's noise-free error on the shared part (21% / 11% / 15%) as on the rule-specific part (22% / 14% / 19%; Llama / Gemma-2B / Gemma-9B), every interval above 0. So it also knows, before generating, how much harder a task is overall. Exploratory; the shared part is measured from outcomes here, so no claim about difficulty (the difficulty dataset tests designed difficulty). (B146)
- [MAIN text] Quoted: shared part 21% / 11% / 15% of B2's noise-free error removed. (B147r01)
- [MAIN fig] Figure 6 (predictors): A Evaluation 1 NLL gains (#2 B2 → H2 primary), B noise-free error removed per factor, C encompassing β, D noise-free variance explained B2 → H2. (B153)
- [MAIN text] Pre-specified headline (Evaluation 1): every comparison that adds model internals (#1, #2, #5, #6) improves NLL in every model; H2 reaches AUROC 0.879 / 0.866 / 0.878 against 0.852 / 0.844 / 0.845 for B2 (Llama / Gemma-2B / Gemma-9B). (B156)
- [MAIN text] #1 B1 → H1 (primary): NLL reduction +0.051 / +0.044 / +0.055 nats per outcome. (B157r01)
- [MAIN text] #2 B2 → H2 (primary): NLL reduction +0.033 / +0.032 / +0.035 nats per outcome. (B157r02)
- [MAIN table] Table 2: absolute test NLL and AUROC for structure only, B1, B2, H1 and H2 in each model (5 × 3). Figure 6 shows only differences; readers need the levels (e.g. AUROC 0.791–0.799 for structure only, 0.844–0.852 for B2, 0.866–0.879 for H2). (B159)
- [MAIN text] Robustness, one or two sentences: computing AUROC within each rule type and averaging over types removes the credit for knowing the type, and the gains from model internals get larger (#2 +0.054 / +0.037 / +0.050 within type vs +0.027 / +0.022 / +0.032 pooled; Llama / Gemma-2B / Gemma-9B). Honest clause: the NLL gain is uneven (27% of Llama's #2 gain comes from letter frequency, 36% / 34% of the Gemmas' from quotation), and dropping that one type leaves +0.027 / +0.023 / +0.026. (B161)
- [MAIN text] Quoted: within-type AUROC gain #2 +0.054 / +0.037 / +0.050. (B162r02)
- [MAIN text] One sentence: weighting rule types equally and recalibrating every predictor on training-pool predictions leave the primary gains essentially unchanged, so they come from ranking which rules will break, not from calibration. (B165)
- [MAIN text] Pre-specified Evaluation 2, in words: H2 beats B2 (#2) on position, adding a rule, companion and task in all three models (all 12 intervals above 0), and adding the hidden state to B2 (#6) helps on all four. Honest caveat in the same paragraph: the hidden state in place of the prompt embedding without the rule embedding (H1 vs B1, #1) is worse for Gemma-2B on adding a rule and on companions (significant negative Δ-MSE). (B170)
- [MAIN text] Mention: #1 is significantly negative for Gemma-2B on adding a rule (−1.7) and companions (−2.4 ×10⁻³). (B171r01)
- [MAIN text] Quoted: #2 positive in all 12 factor × model cells. (B171r02)

### Results: using the predictions

- [MAIN text] Choosing the ordering with the lowest predicted risk, scored exactly on the observed orderings (no simulation): H2's choice cuts the per-rule violation rate by 2.8 / 4.1 / 2.6 pts against a random ordering, B2's by 1.8 / 3.1 / 2.2 (difference +1.0 / +1.0 / +0.4, above 0 on test and train); H2's choice raises the share of responses that follow every rule by 3.0 / 2.7 / 5.0 pts; it captures 63% / 70% / 60% of a leave-one-response-out oracle's gain, B2 44% / 54% / 49% (Llama / Gemma-2B / Gemma-9B). Shown in Figure 7. (B178)
- [MAIN text] Quoted: all-followed gain with H2's ordering +3.0 / +2.7 / +5.0 pts. (B179r04)
- [MAIN fig] Figure 7 (order choice). It turns the predictive result into a use. (B181)

### Limitations and conclusion

- [MAIN text] These tasks and rules were not chosen to vary in difficulty, so the data cannot say why a task affects a rule (the task may be hard overall, hard for that rule, or the rule fragile); the difficulty-controlled dataset is designed to separate these. (B151)
- [MAIN text] The exploratory claims will be re-tested on the sealed difficulty dataset under a specification frozen on 2026-12-02 (12 primary claims, Holm across the family). (B201r36)
- [MAIN text] Some types appear in only 6–8 test pools (capital word frequency and number words in 6), so their per-type intervals rest on few clusters and may be too narrow. (B204r07)

## Appendix, by section

### Appendix: data and methods

- [APPENDIX] Appendix methods: the pool-level sign-flip test (100,000 sign flips, pool as the independent unit) and the 10,000-draw pool bootstrap. The main text names the test and the resampling unit only. (B031)
- [APPENDIX] Appendix methods: the position size subtracts the variation between orderings within a slot (a slot averages only 2 orderings in most test contexts, and those also move the other rules); shuffling slot labels gives ≈ 0 at every k ≥ 3. Cut the history ('was 7.6 / 13.4 / 10.8'). (B049)
- [APPENDIX] Appendix methods, stated once for all four factors: the encompassing regression (weighted least squares of each observed shift on both predicted shifts, cell fixed effects crossed with tenths of the predicted risk of the two prompts, so the control never uses outcomes); β > 0 = adds information; R²true = 1 − (MSE − noise) / (variance − noise); the pre-registered reading rule (β test interval above 0 and positive on train) is met in all three models. Cut the sha256 and code pointers. (B059)
- [APPENDIX] Appendix methods: 'noise-free error removed' = the probe's reduction of the baseline's squared error as a share of the part of that error that is not binomial noise; subset differences use this version; strong pairs and high types are cross-fitted on the training pools. Cut the history ('as shown before 2026-12-02'). (B060)
- [APPENDIX] Appendix methods: the additive companion model (shift X → Y = θ_Y − θ_X, weighted least squares, effects relative to the median companion of the target), BH over cells with ≥ 6 pools, and the additivity check. Cut the comparison with the earlier relative effects. (B100)
- [APPENDIX] Appendix methods: double-centring of the 3 tasks × k rules table and exact binomial noise removal for the interaction. (B130)
- [APPENDIX] Appendix methods: how awkwardness is measured (rule-free responses, verifiers plus a continuous distance, z-scored within type on training cells), double-centring (so task and rule difficulty play no part), stacking, the overlap-share formula, per-type pattern (largest for sentence counts and placeholders, about 0 for quotation), specs, and a pointer to test c (decoding awkwardness, next box). (B143)
- [APPENDIX] Appendix methods: the shared and rule-specific parts and their exact noise; the decoding set-up (ridge per type on a 20% sample of configurations, random projection of the hidden state, penalty by out-of-fold R², TRAIN fit applied to TEST); the logged deviation widening the penalty grid to 10⁹. (B150)
- [APPENDIX] Appendix methods: order sets (pool, task and exact rule set with ≥ 2 observed orderings; 66,858 on test), the argmin choice rule and the oracle. One sentence of it in the main text. (B180)
- [APPENDIX] Appendix methods: variance ratio and the independence prediction (product of 1 − each rule's rate in the other 4 responses). (B192)
- [APPENDIX] Noise corrections: exact for companion and task (one prompt vs one prompt) and for the task × rule interaction; position also removes between-ordering variation. (B204r03)
- [APPENDIX] Must disclose: Gemma-9B's stop token did not end sampling, so 99.95% of its responses were cut at the first end-of-turn marker; declared in the pre-specification addendum. Consider a footnote in Setup. (B204r09)

### Appendix: violations grow with k

- [APPENDIX] Appendix table: per-rule violation and all-followed by k with 95% pool-bootstrap intervals. Figure 2 shows it in the main text; quote only k = 1 and k = 10 (rows below). (B015)
- [APPENDIX] Appendix table: per-type change from alone (k = 1) to among 10, paired on the same exact rules, delete-one-pool jackknife-t intervals, BH across 45 type × model tests. Significantly worse among 10 for 3 / 5 / 5 of 15 types, none significantly better. The two rows named below are quoted in the main text. (B019)
- [APPENDIX] Caption of that table (paired change, jackknife-t with pools − 1 df, BH across 45, 'train' marks the same sign on the training pools). (B020)

### Appendix: position

- [APPENDIX] Appendix table of the pooled end contrasts (test and train, with pools > 0 counts). Rows 1–3 are quoted in the main text. (B029)
- [APPENDIX] Appendix only (first − middle on train). (B029r04)
- [APPENDIX] Figure A1 (last − middle by type and k), pointwise. (B034)
- [APPENDIX] Figure A2 (slot profiles at every k). (B035)
- [APPENDIX] Caption for the by-k table (pointwise intervals; definitions of middle, all others, second-to-last). (B037)
- [APPENDIX] Appendix: keep only the last − middle column of this per-k table (Llama). The other three columns repeat the pooled end contrasts and can be cut. The page header lacks the model name; this is the Llama table. (B039)
- [APPENDIX] As the previous block, Gemma-2B table: keep the last − middle column only. (B040)
- [APPENDIX] As the previous block, Gemma-9B table: keep the last − middle column only. (B041)
- [APPENDIX] Appendix text: why last − middle is the reported contrast (ends − middle includes the first slot; last − all others counts the risky first slot among the others; last − second-to-last is inflated by a dip just before the last slot). Pre-empts the reviewer question. (B043)
- [APPENDIX] Appendix table: the other end contrasts pooled over k (ends − middle, last − all others, last − second-to-last), all significant in every model. (B044)
- [APPENDIX] Appendix only. (B044r02)
- [APPENDIX] Appendix table of per-type position sizes. Replace the permutation p and q columns with the jackknife-t intervals and BH flags used for the type counts (comp_sizes tables); best as one appendix table with position, companion and task sizes side by side. (B050)
- [APPENDIX] Appendix table: matched pairs (noise-free error removed, test and train; matched vs ordering-averaged shift). (B065)
- [APPENDIX] Figure A3 (order matters beyond the rule's own slot). (B187)

### Appendix: adding a rule

- [APPENDIX] Figure A4 (strict-prefix curve). Descriptive; it mixes in the end-of-list effect. (B069)
- [APPENDIX] Appendix methods: strict-prefix construction; train lacks strict 5 → 6 and 6 → 7 pairs because the k = 6 orderings (stacked Williams squares) never extend a k = 5 ordering; test 8 → 9 has only 1,320 prompt pairs. (B071)
- [APPENDIX] Figure A5 (position-balanced cost per added rule, with the tested trend). Placed in the appendix because the result is fully stated in two sentences and Figure 2A already shows violation rising with k; promote it only if the model-specific shape becomes a claim of the paper. (B074)
- [APPENDIX] Appendix table: the frozen shape test (a, b, c with Holm, test and train). Rows a and b are quoted in the main text. (B075)
- [APPENDIX] Curvature is test-only (not confirmed on train): appendix only. (B075r03)
- [APPENDIX] Appendix methods: subset-append measure (risk averaged over orderings that put the rule in slots 2 … k−1) and the orthogonal-polynomial shape test over the 7 per-step means. (B076)
- [APPENDIX] Appendix text: the rule pushed out of last place does not get riskier (within ±1 pt for Llama at steps 2 → 3 to 7 → 8 by equivalence test; safer for Gemma-9B from 5 → 6 to 7 → 8, down to −1.6 pts), consistent with losing the last-slot penalty. (B080)

### Appendix: companions

- [APPENDIX] Figure A6 (companions that matter in every model). (B099)
- [APPENDIX] Appendix subsection heading for the full companion results. (B109)
- [APPENDIX] Caption of Figure A7. (B110)
- [APPENDIX] Figure A7 (companion effects, every cell). (B111)
- [APPENDIX] Appendix table: companion size by k and by side (swap earlier or later); supports the model-specific side and k statements. (B112)
- [APPENDIX] Appendix only. (B112r08)

### Appendix: task

- [APPENDIX] Figure A8 (task families). (B121)
- [APPENDIX] Appendix text, short: two kinds of spread within a type. For number placeholders the task decides (task spread 29 / 49 / 59 pts); for letter frequency the rule's own parameters decide (rates run 0–100% within each model, but task spread only 0 / 2 / 3 pts). (B124)
- [APPENDIX] Optional appendix table (each type's median violation, IQR and task spread); cut if the appendix is long. (B125)
- [APPENDIX] Appendix table: interaction robustness (rules with mean rate 10–90% chosen on two responses and measured on the other three; logit scale). Rows 1 and 5 are quoted in the main text. (B129)

### Appendix: predictors

- [APPENDIX] Appendix: the probes on the last-slot shift (H2 beats B2 and adding H to B2 helps, in every model, test and train). Figure 6 already shows the probe beating the baseline on position as a whole. (B052)
- [APPENDIX] Appendix table: Δ-MSE (×10⁻³) on the last-slot shift for #1, #2, #5, #6, test and train. (B053)
- [APPENDIX] Caption and method of that table (shift definition, Δ-MSE sign, weights, frozen refits on test, out-of-fold on train). Cut the spec and CHANGES.md pointers. (B054)
- [APPENDIX] Appendix table: encompassing regression for position (β, matched-pairs β, R²true B2 → H2, calibration slope; test and train). (B058)
- [APPENDIX] Shown in Figure A9 (same numbers); keep the figure, or this table if exact values are preferred, not both. (B061)
- [APPENDIX] Appendix table: encompassing regression for adding a rule (β, β also holding the appended type fixed, R²true, calibration). (B084)
- [APPENDIX] Shown in Figure A9; keep one of figure or table. (B087)
- [APPENDIX] Appendix table: encompassing regression for companions (β, R²true, calibration). (B104)
- [APPENDIX] Shown in Figure A9; keep one of figure or table. (B107)
- [APPENDIX] Caption: strict one-companion swaps; strong-pair share of swaps about 52% / 57% / 38%. Cut the spec pointers. (B108)
- [APPENDIX] Appendix table: encompassing regression for task (β, β also holding the task families fixed, R²true, calibration). (B134)
- [APPENDIX] Shown in Figure A9 (rows a); the interaction row is quoted in the main text. (B137)
- [APPENDIX] Caption: definitions of task swaps, high / low task-sensitivity types (split at the training-run median, cross-fitted on train) and the interaction residuals. (B138)
- [APPENDIX] Appendix table: overlap share (all types, measurable types, cross-model), awkwardness's value beyond the probe, its correlation with the interaction, and the pre-registered share labelled as gap closed (test and train). (B142)
- [APPENDIX] Appendix only, labelled as gap closed by adding awkwardness to the baseline only; never quoted as the share explained. (B142r06)
- [APPENDIX] Appendix table: noise-free error removed by H2 vs B2 on the shared part, the rule-specific part and both together (test and train). (B147)
- [APPENDIX] Appendix only. (B147r03)
- [APPENDIX] Appendix text (optionally one clause in the main awkwardness sentence): the hidden state decodes more of the rule-specific part of awkwardness than the text embeddings do (R² difference +0.08 / +0.04 / +0.06 on test; above 0 for Llama and, just, Gemma-2B; all three on train), though both decode little (R² 0.03–0.11). (B148)
- [APPENDIX] Appendix table: R² of decoding awkwardness from the text embeddings and from the hidden state, and their difference (test and train). (B149)
- [APPENDIX] Appendix table: Evaluation 1 NLL and AUROC gains with intervals. Figure 6A shows them in the main text; the 'x/15 types' counts can be cut. Rows #1 and #2 are quoted in the main text. (B157)
- [APPENDIX] Appendix table: within-type AUROC gains (#1, #2) with per-type counts. (B162)
- [APPENDIX] Appendix table: within-type AUROC levels; merge with the previous table. (B163)
- [APPENDIX] Appendix table: macro NLL gains (test and train) and NLL gains after recalibration. (B166)
- [APPENDIX] Caption (recalibration = intercept and slope on the logit, fitted on training out-of-fold predictions). (B167)
- [APPENDIX] Appendix table: pre-specified Δ-MSE (×10⁻³) for #1, #2, #5, #6 × 4 factors × 3 models. Figure 6B shows #2 in a more readable unit; the main text must mention the Gemma-2B negatives in rows #1 and #5. (B171)
- [APPENDIX] #5 (secondary) has the same Gemma-2B negatives on adding a rule and companions; appendix, covered by the main-text caveat. (B171r03)
- [APPENDIX] Caption: Δ-MSE definition and weights; multiplicity sensitivity (43 of 48 cells pointwise significant, all survive BH; all 23 significant primary cells survive Holm). (B172)
- [APPENDIX] Figure A9 (where H2 beats B2). (B173)
- [APPENDIX] Appendix text: uncontrolled R²true per factor (H2 explains the most for every factor and model). The controlled version is Figure 6D, so this adds little. (B196)
- [APPENDIX] Optional appendix table (uncontrolled R²true); cut if space is short. (B197)
- [APPENDIX] Caption. (B198)

### Appendix: more findings

- [APPENDIX] Appendix table: order-choice gains, oracle and shares, test and train. (B179)
- [APPENDIX] Appendix table: arrangement sizes, the neighbour comparison and the encompassing results. (B185)
- [APPENDIX] Neighbour comparison is indicative (mixes k): appendix only. (B185r02)
- [APPENDIX] Appendix only. (B185r03)
- [APPENDIX] Caption and method (pair definition, noise-corrected RMS; the neighbour comparison mixes k, so it is indicative). (B186)
- [APPENDIX] Appendix table: variance ratio and observed vs predicted all-followed, test and train. (B191)

### Appendix: analysis registry and robustness

- [APPENDIX] Appendix: introduce a condensed analysis registry, valuable for a paper that mixes pre-specified and exploratory results. Known limits stated here (22 test pools; exploratory claims await the frozen confirmation on the difficulty dataset; one decoding setting per model) also go to Limitations. (B200)
- [APPENDIX] Appendix table, condensed: keep Exhibit, Claim, Test, Multiplicity and Status; cut the Intervals (the same everywhere), Splits and Source columns. Update the exhibit names to the paper labels. (B201)
- [APPENDIX] Mostly a change log (cut); the rows called out below go to the appendix, methods or limitations. (B204)
- [APPENDIX] Interval method: a t(21) jackknife gives the same significance for all 24 Evaluation 1 comparisons; for Evaluation 2 only 2 borderline secondary cells change (task #5 Llama, companion #5 Gemma-2B). (B204r02)
- [APPENDIX] Truncation: 0.45% / 0.34% / 0.01% of test responses hit the 2,048-token limit (0.89% / 0.51% / 0.02% on train), rising with k (Llama 0.09% at k = 1, 1.9% at k = 10), which can slightly affect the length rules (tables/trunc_rates_*.csv). (B204r06)

## Not in the paper

- [CUT] Page text describing the proposed placement. (B008)
- [CUT] Page table listing figure labels; the registry and this audit replace it. (B010)
- [CUT] Build and styling notes. (B011)
- [CUT] Page pointer to Figure 3. (B047)
- [CUT] Within-context permutation counts per type. The page itself says this test cannot rank types; the paper uses the pool-level jackknife sizes instead. (B048)
- [CUT] Spec pointer. (B062)
- [CUT] Per-step strict-curve values; Figure A4 shows them and the primary measure is Figure A5. (B078)
- [CUT] Repeats the encompassing definition (stated once, block B059). (B085)
- [CUT] Repeats the error-cut definition (stated once, block B060). (B086)
- [CUT] Spec pointer. (B088)
- [CUT] Page pointer to Figure 3. (B093)
- [CUT] Within-context permutation test: every type sits at its floor (p = 0.001), so it cannot rank types; superseded by the pool-level sizes. (B094)
- [CUT] The same 10 cells as Figure A6, which also shows the intervals; keep the figure, drop the table. (B098)
- [CUT] Repeats the encompassing definition. Its one extra point (the stricter control with both swapped companion types is not shown because its bootstrap intervals are unreliable; point estimates β 0.69 / 0.72 / 0.73) goes into the appendix methods, block B059. (B105)
- [CUT] Repeats the error-cut definition. (B106)
- [CUT] Page pointer to Figure 3. (B120)
- [CUT] Within-context permutation test at its floor; superseded by the pool-level sizes. (B122)
- [CUT] Duplicates row 1 restricted to k ≥ 3. (B129r04)
- [CUT] Scale reference on the logit scale; not needed. (B129r07)
- [CUT] Repeats the encompassing definition. (B135)
- [CUT] Repeats the error-cut definition. (B136)
- [CUT] Repeats the task card's interaction row, quoted from there. (B147r02)
- [CUT] Section framing for the page. (B175)
- [CUT] Page pointer to Figure 2. (B193)
- [CUT] Pointer to the internal robustness audit file. (B203)
- [CUT] Covered by the position results. (B204r04)
- [CUT] Covered by the predictor results. (B204r05)
- [CUT] Change log (the method is in block B059). (B204r10)
- [CUT] Change log (cross-fitting is described in block B060). (B204r11)
- [CUT] Change log. (B204r12)
- [CUT] Change log. (B204r13)
- [CUT] Change log (the conventions themselves go in Setup and methods). (B204r14)
- [CUT] Change log. (B204r15)

## Found and fixed during the audit

- **Fixed on the page.** The task card text still described two removed figures (the dot plot and the distribution plot); reworded.
- **Fixed on the page.** The N3 sentence comparing slot and arrangement read ungrammatically; rewritten.
- **Fixed everywhere.** Figures had three naming schemes (old Fig 1–10 / A1–A4, page tags 'Main 1–7', file names with old numbers). Files now have descriptive names with no numbers, and every label (Figure 1–7, A1–A9, Table 1–2) comes from one registry, figure_registry.py.
- **Fixed on the page.** Rounding: the position card said the probe removes '17% / 19% / 19%' of the baseline's error on pairs without the last slot; the table values are 17.5 / 19.5 / 18.9 (truncated, not rounded). The text now gives the exact values. A scan of every number triplet in the page text against its section's tables found no other rounding mismatch.
- **Fixed in the audit tooling.** The outline extractor listed a cell's plain text before its tagged text, so test and train values could appear swapped in outline.txt; it now keeps document order. The notes were written from the HTML order and were not affected.
- **Added after the audit.** The awkwardness result (task card): awkwardness accounts for a modest part of the probe's task edge (overlap share 16% / 25% / 16%; 17% / 25% / 31% cross-model). The originally pre-registered share (36–71%) overstated it because it also counted awkwardness's own predictive value; a dated addendum (PRESPEC_awkwardness_overlap.md) fixed the estimand before the run.
- **Added after the audit.** Two K10 task results (task card, exploratory): the probe's task edge is as large on the part of the task effect shared by all rules (21% / 11% / 15%) as on the rule-specific part (22% / 14% / 19%); and the hidden state decodes more awkwardness than the text (R² difference +0.08 / +0.04 / +0.06). Spec pilots/k10_task_extras/PRESPEC_task_extras.md, one logged deviation (penalty grid).
- **Fixed on the page.** Truncation: the failure note called 0.54% / 0.37% / 0.01% the share of test responses hitting the token limit, but that is the share of response × rule checks (prompts with more rules count more and are truncated more often). The share of responses is 0.45% / 0.34% / 0.01%, which the robustness row already gave. Both sentences now come from a saved table (tables/trunc_rates_*.csv). An earlier version of this audit had flagged the robustness row instead; that was wrong.
- **Page cosmetics.** The three per-k position tables in card A ('By k, per model') have no model name in their headers; they are Llama, Gemma-2B, Gemma-9B in that order.
