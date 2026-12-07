# Review round 1: scientific

Reviewed: `paper_acl/reviews/round1_snapshot/main.pdf` (15 pages; identical byte-for-byte to `paper_acl/latex/main.pdf` at the time of reading), with `round1_snapshot/pages/`, `round1_snapshot/sections/` and `round1_snapshot/CLAIM_LEDGER.csv`.
Reviewer context: fresh agent, read-only. Protocol: `review_protocol.md` Part A (all nine dimensions).
Nothing was fitted or rerun. Saved CSV tables and analysis scripts were opened to check numbers and to trace finding B3. No sealed or difficulty-dataset file was opened. No manuscript text left the machine.

Line numbers are the review-ruler numbers in the PDF. "Needs author" = the fix changes a claim, an analysis or a decision that is the author's.

---

## Findings, ordered by severity

### Blockers

**B1. Registered primary comparisons were dropped and the paper says they did not exist.**
- Location: p.9 Limitations l.591-593; also p.3 §3.2 l.207-208, §3.3 l.229-232, Table 1.
- Quote: "Only the comparison of the probe with the original text baseline was registered before the held-out pools were opened."
- What is wrong: the registered specification (`results/k10_paper/prespec/K10_TEST_PRESPEC.md`, item 2) names four primary comparisons (#1 B1→H1, #2 B2→H2, #3 B2→A2 rule-conditioned attention, #4 H2→A2) and four secondary ones (#5-#8). The paper reports #2 only. `results/k10_paper/test/tables/eval1_contrasts.csv` holds the others. On the registered primary metric (NLL reduction), the attention predictor beats the text baseline by more than the probe does (#3: 0.041 / 0.033 / 0.051 against #2: 0.033 / 0.032 / 0.035) and beats the probe itself on two models (#4: Llama 0.008 [0.001, 0.014], Gemma-2B 0.001 [-0.008, 0.011], Gemma-9B 0.015 [0.006, 0.026]). `CHANGES.md` l.158-165 records that all attention analyses were removed by an owner decision on 2026-12-02, after the held-out results were seen.
- Why it matters: this is a pre-specified primary analysis silently dropped, and the dropped result cuts against the framing that a linear hidden-state probe is the pre-generation predictor of interest. The Limitations sentence is false as written. Under the ACL ethics policy this is selective reporting.
- Fix: state the full registered family in §3.3 or Appendix B, report #1, #3, #4 (and #5-#8) in an appendix table with the same intervals, and say in the main text that an attention-based predictor was registered, what it showed, and why the paper studies the hidden-state probe. Correct the Limitations sentence. Registered Brier and ECE ("also reported" in the spec) should appear in the appendix too.
- Needs author: yes (it reverses an owner decision on scope; the factual correction of l.591-593 does not).

**B2. Table 1 labels the within-type AUROC gain "registered"; it was not.**
- Location: p.4 Table 1, first block, row "Within-type AUROC gain"; caption last sentence; abstract l.013-014.
- Quote: "The first comparison was registered; the second was adopted post hoc."
- What is wrong: the registered spec fixes NLL as the primary metric and lists Brier, AUROC and ECE. Within-type AUROC is not in it. The ledger agrees: `wtGainReg*` (id `direct`, source `auroc_within_type_gain.csv`) has status `exploratory_replicated` ("specification frozen before this run, pools previously opened"), not `prespecified_heldout`. The paper then leads with this metric (abstract, §4) on the post hoc baseline.
- Why it matters: a wrong "registered" label on the paper's headline metric.
- Fix: mark the row as a metric added after the pools were opened (in the row label and caption); put NLL, the registered primary metric, first in the table and in §4. Consider quoting the registered NLL or AUROC gain in the abstract, with the within-type figure second.
- Needs author: partly (relabelling no; which number leads the abstract yes).

**B3. The task-general / task-specific split on held-out pools (Table 3, Figure 2B, §5.2, and S1-S2 of Table 7) is not weighted as the frozen specification and §3.3 say. This is also the cause of the 0.32 vs 0.77 discrepancy, which the draft still carries as a TODO.**
- Location: p.5 footnote 1 and l.373-378; p.11 Appendix D l.842-848; p.4 l.297-306; p.12 Table 3; p.5 Figure 2B; p.14/15 Table 7; p.3 §3.3 l.224-226.
- Quote: "Contrasts are weighted hierarchically so that long lists, which are far more numerous, do not dominate."
- What is wrong (traced from code and saved tables, nothing rerun):
  - Both pipelines build the registered contrasts with `encompassing.build`, which computes the hierarchical weights (`hier_weights`: equal per count k, then pool, task, list context, pair) over **all** held-out lists, i.e. the full design with every subset (45 / 120 / 210 / 252 / 210 / 120 / 45 / 10 / 1 lists at k = 2..10). Both then keep only the original chain lists (10 per count).
  - `pilots/behaviour_factors/bf_reg_build.py` (feeds `heldout_summary_test.csv`, Table 4) then **recomputes** the weights on the retained contrasts (`D["w"] = ENC.hier_weights(D, *HW[factor])`), as its specification requires (PRESPEC_ordered_relationships §1, "recomputed on the retained contrasts").
  - `pilots/results_page_v2/explain_l1.py` (feeds `explain_l1_test.csv`, Table 3) filters the rows and **keeps the full-design weights**. A retained list at count k therefore carries 1/C(10,k) of its stratum instead of 1/10, so stratum k gets relative weight 10/C(10,k): about 1 for k = 9 and k = 10, 0.22 for k = 2 and 8, 0.04 for k = 5. Counts 9 and 10 carry roughly 73% of the weight; the middle counts almost none. `explain_p12.py` (S3, S4) has the same filter-without-reweighting pattern.
  - On training pools every list is original, the filter is a no-op, and the two pipelines agree to six decimals (0.970088 in both for Llama position). That is why they agree on training pools and differ on held-out pools.
  - Check from saved tables: in `explain_l1_test.csv` the "k 2-9" estimate equals the 10/C(10,k)-weighted combination of the "k 2-4", "k 5-7", "k 8-9" rows to three decimals and not the equal-per-count combination, for every model and quantity tried (e.g. Llama `advantage_total|reg`: actual 1.911, 10/C(10,k)-weighted 1.911, equal-per-count 1.338; Gemma-2B 2.899 / 2.899 / 4.028). In `explain_l1_train.csv` and `explain_l1_test_alllists.csv` the same check gives the equal-per-count value exactly.
  - PRESPEC_position_explanations §3 defines the estimand "with the registered weights (equal weight per count k, then per pool, task, list and slot pair). S1 uses all counts (nine strata)". The held-out primary run did not compute that. No deviation is logged in `CHANGES.md`.
- The discrepancy is not confined to the one cell the draft flags. Same component, same triplets, Table 3 vs Table 4 (B2 vs H2): position 0.77 / 1.94 / 0.78 vs 0.32 / 2.89 / 0.71; appending 0.86 / 0.83 / 1.82 vs 0.79 / 1.56 / 1.84; companions 1.12 / 3.00 / 2.30 vs 1.04 / 3.42 / 1.96. After the table, Gemma-9B position is 0.19 [0.03, 0.35] in §5.2 and 0.01 [-0.19, 0.20] in §6.3.
- Why it matters: (i) a number that is called frozen was not computed as frozen; (ii) §3.3's description of the weighting is false for these exhibits, which are dominated by the longest lists; (iii) the footnote and Appendix D tell the reader the cause is unknown; (iv) "Llama has no positional advantage to close" depends on which weighting is used (see M1). By count band (`explain_l1_test.csv`) Llama's task-general advantage is 0.25 / 0.22 / 0.91 for k 2-4 / 5-7 / 8-9, so it sits at long lists.
- Fix: rerun `explain_l1.py`, `explain_p12.py` and `explain_pos_spec_summary.py` on held-out pools with weights recomputed on the retained lists, report those as the specified estimand, label the change as a correction made after the run and keep the as-run numbers beside them (as was done for the scaling correction). Replace the footnote and the Appendix D paragraph with the explanation. Until then no wording about Llama position is final. Qualitatively S1 looks robust (task-specific advantage after the table is positive in every count band for all three models) but the values will move.
- Needs author: yes (go-ahead for a held-out rerun and a logged deviation). The explanation itself can be written now.

**B4. Pre-specified statements are missing or relabelled.**
- Location: p.6 §7.1 l.433-439; p.14 Table 6; p.13 Table 4; p.5 l.376-378.
- Quote: "the two position tests fail; the remaining 22 of 24 tests pass after Holm adjustment within model."
- What is wrong:
  - PRESPEC_task_explanation has four primary statements. **P4** (probe predicts the task-dependent part of position shifts better, within-triplet R² gain, `explain_b1_test.csv`) is not in the paper or the ledger. It held (0.119 [0.078, 0.156] / 0.060 [0.044, 0.075] / 0.070 [0.028, 0.113]; Holm p 0.0004 / 0.0004 / 0.002 per `claims.yaml` C3.0), so nothing is hidden by its absence, but a primary statement is unaccounted for.
  - **P2** was specified on the registered pair from `explain_g_test.csv` (0.88 / 0.48 / 0.53). Table 6 prints the table-pair, corrected-scaling value (0.85 / 0.49 / 0.56) and tags it "(P2)".
  - **P1** was specified on B2 vs H2 (0.59 / 0.79 / 0.81). §7.1 quotes the table-pair values (60 / 80 / 79) and then says "The frozen specification required this share to be at least half, which holds". The rule was on the point estimate; Llama's interval is [48, 69] (table pair) or [47, 69] (frozen pair). Say so.
  - Holm-adjusted p-values for P1-P4 are nowhere in the paper.
  - PRESPEC_ordered_relationships has eight tests per model: S1a-c, S3, S4 and **S5a-c** (closure larger in the half of triplets with the larger ordered-companion behaviour component). Table 4 and the text never define or tabulate S5; the reader cannot tell what the 24 tests are or which second Llama test failed (S5a, 0.12 [-0.10, 0.40]).
  - The specification's "shared-property" decision (S1a-c, S3 and S4 in the same model: holds on the two Gemma models, fails on Llama) is not stated.
- Why it matters: "every pre-specified analysis accounted for" is the protocol's test and the paper's own promise in §9.
- Fix: add S5 rows to Table 4 with a one-sentence definition; add P4 and the frozen-pair P2 to Table 6 with Holm p; state the shared-property outcome per model.
- Needs author: no (all values exist in saved tables), except a held-out table for P4 must be added to the ledger.

**B5. A false statement about which lists the held-out analyses use.**
- Location: p.10-11 Appendix A l.783-786.
- Quote: "unless stated otherwise, held-out analyses use the lists that have the same construction as the training lists, and the full design is a secondary analysis."
- What is wrong: nothing is "stated otherwise" anywhere, yet Table 1 and Table 2 (registered Evaluation 1 and 2: every held-out prompt, 775,500 per model), the task analyses (Table 6, Figure 4; PRESPEC_task_explanation §2) and the rank correlations (Table 5; PRESPEC_strength_order §2, full design primary) all use the full design. Only Tables 3, 4 and 7 use the original chain lists.
- Why it matters: it produces a visible contradiction a reviewer will find: Table 2 gives the probe's positional advantage as 2.00 / 4.56 / 2.44, while the two parts in Table 3 sum to 2.13 / 2.55 / 1.12 for what the captions describe as the same quantity (Figure 2A vs 2B).
- Fix: state the support in every caption (full held-out design, or original chain lists), and say in §5.2 why the split uses a different support from Figure 2A. Give the held-out prompt count in §3.1.
- Needs author: no.

**B6. The draft is not submittable as it stands (desk-rejection risk).**
- Location: p.8 §8 and §9 "Reserved" boxes; p.5 footnote 1; p.11 l.848; p.9 l.640-641; p.14 and p.15 (Table 7 printed twice with different row labels, the second wider than the text block); p.9 Acknowledgments in an anonymous submission.
- Quote: "The specification is not yet frozen and no held-out result exists."
- What is wrong: two numbered sections contain no result, three TODO marks are in the PDF, one table is duplicated. §8 is not optional for the argument: without the other-model control the paper cannot say the advantage belongs to the generator's own state (it says so itself at l.530-538), yet the title, abstract and conclusion are worded around "the model's hidden state".
- Fix: either complete §8 before submission or remove §8-§9 and move the own-state caveat into the abstract and discussion; delete the duplicate table; resolve the TODOs (B3 resolves two).
- Needs author: yes for §8-§9 and the disclosure; no for the duplicate table.

### Major

**M1. The Llama position failure is explained away, and a pre-specified secondary analysis contradicts the explanation.**
- Location: p.5 l.373-377; Figure 3 caption.
- Quote: "is not distinguishable from zero, so there is nothing to close and the two position tests fail".
- What is wrong: the specification's secondary run on the full held-out design (`heldout_summary_test_alllists.csv`) gives Llama a task-general positional advantage of 0.74 [0.31, 1.20] and a closure by ordered companions of 0.14 [-0.09, 0.38] (Holm p 0.14). There the advantage exists and ordered companions still do not close it. The other pipeline also gives 0.77 [0.38, 1.21] (B3). The secondary refit closure in Table 4 is 0.22 [0.03, 0.46]; the text does not mention it either.
- Why it matters: a failed pre-specified test is presented as vacuous when the evidence is that the ordered account does not hold for position on Llama.
- Fix: report the failure plainly, give the full-design row beside it, and drop "nothing to close" from the text and the Figure 3 caption unless the corrected rerun (B3) supports it.
- Needs author: yes (wording of a negative result).

**M2. The three-task correction assumes independent tasks, but pools were built by maximum-diversity grouping.**
- Location: p.11 Appendix C l.824-830; p.9 l.618-620; p.10 Appendix A l.772.
- Quote: "Under the assumption that the three tasks' specific parts are independent draws".
- What is wrong: `docs/decision_tracker.md` l.15-16 and `METHODOLOGY.md` l.128 state that a pool's three tasks come from three different task families by greedy max-diversity grouping. Tasks drawn to be unlike each other are not independent draws; within-pool dispersion then overstates the population task-specific variance, so the corrected task-specific component (x1.5) is biased up and the task-general one down, by an amount that depends on how much families matter. The paper does not say how pools were formed. Separately, the formula at l.823 writes the task-dependent term as a sum over j; the factors 1.5 and 0.5 are correct only for the mean over the three tasks (as the code computes).
- Why it matters: the split is the paper's second contribution; every general/specific number inherits the assumption.
- Fix: describe the grouping in Appendix A; state the direction of the bias in Appendix C and Limitations; report the uncorrected split and the "exact sample split" (already computed, C2.13) in the appendix as bounds; correct the formula to (1/3)Σ_j.
- Needs author: no for disclosure and formula; a sensitivity analysis beyond saved tables would need the author.

**M3. "Beyond the prompt text" is wider than the evidence; the baseline is one frozen sentence encoder.**
- Location: title; abstract l.011-016; p.8 l.543-547, l.569-571; p.3 §3.2.
- Quote: "part of its value can be had from the prompt alone once order is represented explicitly."
- What is wrong: the pre-generation state is itself a deterministic function of the prompt text, so everything the probe predicts is "from the prompt alone". What is shown is an advantage over a frozen BGE-M3 embedding with linear heads. The probe also gets one tuning dimension the baseline lacks (layer chosen from five by cross-validation) and a larger input. Not reported: absolute performance (overall AUROC, NLL, calibration of either predictor), a structure-only predictor (it exists; it is used as a path check), a fine-tuned text reader (an earlier LoRA baseline was retired), and the other-LLM state (§8, empty).
- Why it matters: reviewers will read the title as a claim about information not available in the text (R2, R4, R1).
- Fix: retitle or qualify ("beyond a sentence-embedding baseline"); add absolute metrics and the structure-only row to Table 1; state the layer-selection asymmetry in §3.2, not only the dimension in Limitations.
- Needs author: yes (title, which baselines to add).

**M4. Status labels are missing at the headline claims and wrong in several captions.**
- Location: abstract l.011-026; p.2 l.098-102; Figure 2 caption; Table 3 first block header; p.11 l.867; p.12 l.910.
- Quote: "Position rows are registered statements of a frozen analysis".
- What is wrong: by the paper's own §3.3 vocabulary, "registered" means specified before the pools were opened. The position, ordered-relationship, strength and task specifications were all frozen after opening (each spec says so: "not a registered one"). Yet Figure 2, Table 3, Appendix E ("six registered correlations") and Appendix G ("five registered statements") call them registered. Within Table 3's "registered" block only "task-specific, with table" is a primary statement (S1); the other three rows are listed as secondary in the spec. The abstract's three headline numbers are, respectively, a post hoc baseline on a non-registered metric (3.2-5.2), a frozen-after-opening analysis (22-54%) and a frozen-after-opening analysis on the post hoc pair (60-80%); none is labelled, and contribution (ii) says only "held-out evidence". For Gemma-2-9B the registered addendum was written after its held-out responses had been verified and its observed effects reported, and after the other two models' results were known; the paper treats all three models alike.
- Fix: replace "registered" by "frozen" in those four places and mark S1 as the only primary row; add one clause to the abstract and contribution (ii) on what was registered; disclose the Gemma-9B timing in Appendix B or Limitations.
- Needs author: no, except the abstract wording.

**M5. The transfer test is described more strongly than the Llama result allows.**
- Location: p.5 l.348-355; Figure 3 caption A.
- Quote: "should forecast replacements on the after side and not on the before side. On held-out pools it does".
- What is wrong: on Llama the before-side gain is 3.05 [1.62, 4.66], clearly positive and 43% of the after-side gain. The tested statement (S3) is after minus before > 0, which holds in all three models.
- Fix: "forecasts after-side replacements better than before-side ones (difference 4.0 / 15.4 / 13.4); on Llama the before-side gain is also positive." Same in the caption.
- Needs author: no.

**M6. Causal and explanatory verbs on exploratory, predictive-overlap evidence.**
- Location: p.4 l.317-319 (heading 6.1 and first sentence); p.4 l.303-306; p.5 l.383-384; p.8 l.548-553.
- Quote: "We first ask which properties of a list drive the task-general shifts".
- What is wrong: §6.1 is a variance accounting on training pools; "drive" is causal, and the heading "What the text baseline misses is ordered" states an exploratory training-pool result as a finding. "Order explains part of the task-general advantage" (l.383-384) is closure, i.e. shared predictive information; on one model it is a quotation result and on another it fails for position. "was therefore largely list structure" (l.303-305) rests on the post hoc table.
- Fix: "account for" in place of "drive"; make the heading a question or add "(training pools)"; "overlaps with" in place of "explains" at l.383; add "post hoc" at l.303.
- Needs author: no.

**M7. Multiplicity and selective reporting across many frozen runs are not addressed.**
- Location: p.3 §3.3; p.9 l.595-599.
- Quote: "The explanatory analyses were run under specifications frozen before their own runs".
- What is wrong: the repository holds more than twenty hashed specifications that were run on the same 22 held-out pools (append decomposition, companion additive, encompassing, matched position, last-slot shift, N1-N4, inference hygiene, cross-fit splits, ...). The paper reports four and does not say how many were run or what the others showed. Holm is applied within model within spec only; nothing covers three models x specs. Intervals are percentile bootstraps over 22 clusters and condition on the fitted heads (training-pool variability is not included); neither is stated. The table-augmented predictors have non-converged per-type heads (number-placeholders on Llama; number-placeholders and keyword-frequency on Gemma-9B) and a sensitivity run exists; only the quotation head of the secondary refit is mentioned.
- Fix: one appendix paragraph listing every frozen held-out analysis with its outcome and whether it is in the paper; state what the intervals do and do not cover; report the convergence sensitivity.
- Needs author: yes (which analyses to list; the list should be complete).

**M8. Two "controls" use held-out outcomes of the pools being scored, and the text does not say so where the claim is made.**
- Location: p.7 l.504-508 and l.509-513; p.7 l.469-474.
- Quote: "Controlling for the observed risk level, a sensitivity component ... remains in all three models".
- What is wrong: the risk level is estimated from the same pool's held-out responses in other chains (spec: "generation-assisted"), and single-instruction compliance is the held-out k = 1 responses of the same task-instruction cell. The second is disclosed as a diagnostic; the first is not. Overlap with single-instruction compliance is close to overlap with a noisy measurement of the outcome itself, so "much of that overlaps with ... its compliance with the instruction given alone" (abstract) is weaker than it sounds.
- Fix: say "generation-assisted" at l.504 and in Table 7; in the abstract and §7.2 say that single-instruction compliance is measured behaviour on the same pair.
- Needs author: no.

**M9. Reproducibility gaps (ARR reproducibility 2 of 5 as written).**
- Location: Appendices A-B.
- What is missing: model and encoder revisions; chosen layers (16 / 27 / 21 per AUTHOR_DECISIONS, unconfirmed) and the five candidates; penalty grids, the tie rule and the sparse-type fallback; precision and backend of the feature pass; chat template, an example prompt, maximum generation length, the end-of-turn cut for Gemma-9B; how pools, tasks and the 50/22 split were formed; the declared deviations of the registered spec (near-balanced orderings at k = 6 and 10, Gemma-2B replacing a first-choice model, five responses instead of twenty); compute; code and data availability; a citation for Holm.
- Needs author: partly (availability statement, confirmation of layer indexing).

**M10. The claim ledger does not yet do its job.**
- Location: `CLAIM_LEDGER.csv`.
- What is wrong: `verified` is empty in all 771 rows; there are no non-numeric rows, so no textual claim (e.g. "all four changes in all three models", "Both tests hold in all three models", "22 of 24") is in the ledger; 72 C2.33 rows (appending and companion split) have scope "50 training pools, out of fold" and status `exploratory` while their source is `explain_l1_test.csv` and the paper presents them as held-out; 21 rows carry id `direct` with no registry claim; P4 and S5 have no rows.
- Fix: fill `verified`, correct the C2.33 scope and status, add rows for each qualitative claim and for P4 / S5.
- Needs author: no.

### Minor

1. p.4 l.308-309 "a task-specific advantage is clear only on Llama": Gemma-9B companions with table is 0.47 [0.04, 1.05].
2. p.4 l.263-272: the descriptive effects (1.7 / 2.1 / 1.3 points etc.) have saved intervals (e.g. [1.2, 2.2]) that are not printed, and no status label although §3.3 promises one.
3. Effect sizes in units of 10⁻³ squared probability have no reference. Give the share of the real shift captured by each predictor for all four factors (it is given only for the task, l.280-282).
4. p.5 l.335-341: in the chosen example the table-augmented text baseline (-56) is closer to the observed shift (-55) than the probe (-48); say so, since it is the point of the section.
5. p.7 l.489-490 "A quarter to a half": the values are 26-44%.
6. S4 (short-list reference; fails on two of three models) appears only in the Table 7 caption; one clause in §7.3 would report it where S3 is reported.
7. R5 failure on Gemma-9B is in the Table 5 caption only; the main text mentions R2.
8. B2, H2 (and B1, H1 if added) are never expanded; "T" is introduced as a table of "type-level facts", which reads as outcome-derived; say they are prompt features.
9. Minus signs are typeset as hyphens in running text ("-55", "[-0.12", "-24 [-191, 57]", "-5.9").
10. p.3 l.175-179: the target is the mean of five outcomes, but the heads are fitted on per-response outcomes; say which.
11. Natural-response properties use 20 samples, everything else 5; note the different sampling in §7.2.
12. Appendix E: the intervals are said to cover "about three-quarters of the time"; say that they are displaced upward (point estimates sit at the lower end in Table 5), which is what the reader sees.
13. p.8 l.559-560 "depends heavily on one instruction type on two of three models": per §6.4 it is one model that is "a result about quotation" (Gemma-9B) and Gemma-2B keeps a clear closure without quotation; align the two statements.

---

## Dimension summary (protocol Part A)

1. Scientific validity: B3, M1, M2, M3, M8. Constructs are operationalized where first used (target l.175-179, contrast l.214-219, closure l.365-367).
2. Claim-evidence alignment: B1, B2, M4, M5, M6. Abstract and conclusion are not stronger than the results sections apart from the unlabelled headline numbers; the conclusion's "Interpretation" caveat is appropriate.
3. Methodological soundness: no train/held-out leakage found in the code paths read (held-out predictions come from all-training fits; augmentation coefficients and feature constants are from training pools). Baseline fairness: M3. Choices after seeing held-out data: the table baseline and the scaling correction are disclosed; the removal of attention is not (B1); weights (B3).
4. Statistical rigour: M7, M2; pool is the unit throughout (checked in `bf_heldout.py`, `explain_l1.py`); paired differences are bootstrapped as paired.
5. Pre-specification and status: B1, B2, B3, B4, M1, M4. Reported correctly: Llama frozen behavioural-reference failure (-24 [-191, 57], p.7 l.480-488 and Table 6), Gemma-9B R2 / R5, S3-S5 by model, 22 of 24.
6. Novelty and significance: not checked against the cited papers (see below). The related-work paragraph is specific about the three closest papers.
7. Reproducibility: M9; score 2.
8. Objections: below.
9. Scores: below.

---

## Numbers checked

All 771 ledger rows were recomputed from their `source_file` / `row_filter` / `column` / `scale` and compared with `value`: 771 match, 0 mismatch, 0 missing files. The rows below were in addition read off the PDF pages and compared with the ledger and source.

| Value (macro) | PDF location | Source table | Match |
|---|---|---|---|
| 74-87% all followed, k=1 (`allKone`) | abstract l.004; p.1 l.039 | `failure_by_k.csv` | yes |
| 0.1-3.8% at k=10 (`allKten`) | abstract l.004-005 | same | yes |
| 16/26/13 → 30/46/26% (`violKone`, `violKten`) | p.3 l.173-174 | same | yes |
| 3.2-5.2 points (`wtGainTblPct`) | abstract l.014 | `auroc_within_type_gain_tbl.csv` | yes |
| 0.694/0.709/0.688 → 0.746/0.740/0.733 | p.3 l.249-250 | same | yes |
| AUROC gain .027 [.021,.033] etc. (`aurocReg`) | Table 1 | `test/tables/eval1_contrasts.csv` | yes |
| NLL .033 / .032 / .035 (`nllReg`) | Table 1 | same | yes |
| NLL with table .031 / .025 / .029 | Table 1 | `registered_tbl/.../eval1_contrasts.csv` | yes |
| within-type gain .054 / .037 / .050 (`wtGainReg`) | Table 1 | `auroc_within_type_gain.csv` | yes (status label wrong, B2) |
| 1.7/2.1/1.3 points (`lastMid`) | p.4 l.264 | `sig_position_last_mid_test.csv` | yes |
| 1.8/2.4/1.4 (`appendCost`) | p.4 l.267 | `append_trend_shape_test.csv` | yes |
| SD 19/22/21 vs 8/10/8 | p.4 l.270-271 | `comp_varsplit_test.csv` | yes |
| 14/11/12% and 28/20/28% | p.4 l.281-282 | `explain_b2_test_tbl.csv` | yes |
| Position 2.00 [1.50,2.53] / 4.56 / 2.44 | Table 2 | `eval2_position_skill.csv` | yes |
| Task with table 13.06 / 10.56 / 13.40 | Table 2 | `registered_tbl/.../eval2_task_skill.csv` | yes |
| 0.77/1.94/0.78 (`posGenReg`) | p.4 l.299; Table 3 | `explain_l1_test.csv` | yes (weighting, B3) |
| 1.36/0.61/0.34 (`posSpecReg`) | p.4 l.300 | same | yes |
| 0.05/0.44/0.19 (`posGenTbl`) | p.4 l.302 | same | yes |
| 41/39/49%, 64/63/72%, 48/57/64% | p.4 l.322-327 | `behaviour_registered_train.csv` | yes |
| 61/51/29, 6/4/5, 32/52/36 | p.4-5 l.330-334 | same | yes |
| -55, -9, -48, -56 (Gemma-9B example) | p.5 l.338-340 | `examples_slot_fixed_train.csv` | yes |
| 7.0/15.9/7.5 and 3.1/0.5/-5.9 | p.5 l.353-354 | `heldout_summary_test.csv` | yes |
| 0.63/1.80/1.43 (`trOrder`) | p.5 l.357 | same | yes |
| 40/26/54%, 22/29/29%, 51%, 52% | p.5 l.369-371 | same | yes |
| 0.32 [-0.12, 0.84] (`clAdvPosL`) | p.5 l.374-375 | same | yes |
| Holm p 0.375 / 0.001 | Table 4 | same (0.3746, 0.0008) | yes |
| 0.06/0.41/0.01 (`leftPos`) | p.5 l.381 | same | yes |
| 61/67/61% and 71/94/94% | p.6 l.392-394 | `diag_bytype_test.csv` | yes |
| 0.18/0.18/0.13; 0.19/0.12/0.03; 0.15/0.21/0.16 | p.6 l.405-410 | `strength_order_test.csv` | yes |
| 50/49/54%; 60 [48,69], 80 [69,91], 79 [73,85] | p.6 l.434-435 | `explain_b2_test.csv`, `explain_b2_test_tbl.csv` | yes |
| 46/46/67; 33/54/46; 23/14/28; 56/68/74 | p.7 l.471-474 | `explain_g_test_corrected_tbl.csv` | yes |
| 5/10/0% | p.7 l.476 | `explain_adapt_feasibility_train.csv` | yes |
| -24 [-191,57], 76 [54,103], 104 [68,181] | p.7 l.480-481 | `explain_g_test.csv` | yes |
| 0.46 [0.10,0.83] / 0.32 / 0.29 (S2) | p.8 l.506-507 | `explain_pos_spec_summary_test.csv` | yes |
| 0.21 [0.08,0.35] / 0.13 / 0.12 [-0.01,0.26] (S3) | p.8 l.511-512 | same | yes |
| 21/36/12 → 17/18/7; 24/21/12 → 37/25/25 | p.8 l.518-520 | `explain_org_train.csv` | yes |
| 0.09 [-0.04,0.19] / 0.36 / 0.17 (S5) | p.8 l.521-522 | `explain_pos_spec_summary_test.csv` | yes |
| "22 of 24 tests pass" | p.5 l.377 | `heldout_summary_test.csv`, `replicates` | yes (24 = 8 x 3; S5 undefined in paper, B4) |
| "16 of 18 tests" | Table 5 caption | `strength_order_test.csv` | yes |

Cross-exhibit inconsistencies found (not mismatches with source): Table 3 vs Table 4 for all nine task-general cells (B3); Table 2 vs the sum of Table 3's parts (B5).

---

## The five objections an ARR reviewer is most likely to raise

1. **R1 / R4: the baseline is a frozen sentence encoder and the framing says "prompt text".** No fine-tuned reader, no structure-only predictor, no other-LLM state, no absolute performance; the probe gets a layer search. Status: acknowledged in Limitations ("One baseline") and §8, not answered. Real weakness (M3, B6).
2. **R1: selective reporting of the registered family and of many frozen runs; headline numbers from post hoc comparisons.** Status: unaddressed (B1, B2, M7). Real weakness.
3. **R2: scope.** Three open models of 2-9B from two families, one benchmark, formatting and length instructions, one decoding setting; one of the two explanations is "a result about quotation" on one model and fails for position on another. Status: acknowledged at the claim (§6.4) and in Limitations; "Pre-generation probing is a promising basis" in the abstract is the only place it slips. Partly a request the claims do not require.
4. **R5 / M5: statistics.** Twenty-two clusters with percentile bootstraps; Holm only within model; ratio statistics with denominators near zero; intervals for the correlations admitted to be miscalibrated; the three-task correction's independence assumption contradicted by the grouping. Status: partly acknowledged (Appendix E, Limitations), M2 and M7 unaddressed.
5. **R3 / R4: the "explanations" are overlap with added features, some of which are measured behaviour.** Single-instruction compliance and the risk level are outcome measurements on the same pairs; closure does not show what the hidden state encodes. Status: answered well in the introduction (l.105-108), §7.2 and the conclusion; the abstract's "account for" and the headings of §6 still read stronger (M6, M8). Also likely: **M2** reproducibility (M9) and **G4** undefined B2 / H2 / T.

---

## Scores (ARR scales)

- **Soundness: 2.5 as written; 3.5 is reachable.** Named faults: registered comparisons dropped and denied (B1); a frozen estimand not computed as specified, with an unresolved discrepancy in the PDF (B3); a failed test explained away (M1). The core predictive result (Tables 1-2) is sound and the leakage controls in the code are careful. Single change that most raises it: report the full registered family and fix the weighting.
- **Excitement: 3.** A controlled design that locates a probe's advantage is useful and the negative and heterogeneous results are reported with unusual candour. The explanations are partial, model-dependent, and one is largely one instruction type. Single change: the own-state versus other-model control (§8).
- **Overall: 2.5 (borderline reject as written; 3-3.5 after B1-B6).** Single change: complete or remove §8-§9 and resolve B1-B3.
- **Reproducibility: 2.** Single change: an appendix with revisions, layers, grids, prompt format and a code/data statement.

---

## What could not be checked, and why

- Related-work accuracy and the novelty claim against Heo et al., Ashok and May, Lugoloobi et al.: the papers were not opened (no external lookups were made in this pass). Left to the citation verifier.
- Whether `explain_p12.py` re-normalises the count strata for S3 / S4 further down the script: the filter-without-reweighting pattern was seen, but the remainder of the 400+ line script was not traced. B3 is established for `explain_l1.py` (Table 3, S1, S2) and is probable for S3 / S4.
- The size of the change B3 will make: this needs the held-out rerun, which is outside a read-only review.
- Whether the registered Evaluation 2 code matches its specification beyond the support and weights (only `encompassing.py` and the saved tables were read).
- The outcome of the other frozen held-out analyses not used in the paper (M7): their tables were not opened.
- Figures were checked against their captions and tables at page resolution only; no visual review (Part C) was done. Abstract length, anonymity and template compliance are Part C.
- Nothing was read from the difficulty dataset or any sealed file.

---

## Summary

Blockers 6, majors 10, minors 13.

Priority order for revision:
1. B1 report the full registered comparison family, including attention (author).
2. B3 fix and disclose the held-out weighting; this resolves the 0.32 vs 0.77 TODO (author go-ahead for the rerun; explanation can be written now).
3. M1 restate the Llama position failure (author).
4. B2, M4 correct "registered" labels and label the headline numbers (assistant; abstract wording author).
5. B4 add P4, frozen P2, S5 and Holm p-values (assistant).
6. B5 state the list support per exhibit (assistant).
7. B6 complete or remove §8-§9, remove TODOs and the duplicate Table 7 (author / assistant).
8. M2 disclose the grouping and the bias direction; correct the Appendix C formula (assistant).
9. M3 title and baseline scope; absolute metrics and structure-only row (author).
10. M5, M6, M8 wording (assistant). M7 list of frozen runs (author). M9, M10 (assistant, with author confirmation of layers and availability).
