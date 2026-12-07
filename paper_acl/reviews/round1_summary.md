# Review round 1: summary (2026-12-06)

Four independent subagents reviewed the first compiled draft (frozen copy in `round1_snapshot/`): scientific,
editorial, figures, citations. Reports: `round1_scientific.md`, `round1_editorial.md`, `round1_figures.md`,
`round1_citations.md`. Each finding below was checked against the sources before acting. The revised draft has not
had a second independent round.

Scientific reviewer's scores for the snapshot: Soundness 2.5, Excitement 3, Overall 2.5.

## Accepted and fixed in the draft

| Finding | Check | Fix |
|---|---|---|
| Sci B2: within-type AUROC labelled "registered" | ledger status is frozen-later; registered primary metric is NLL | Table 1 relabelled, NLL first; caption states it |
| Sci B3 / Ed B1 / Fig B1: two estimates of the task-general advantage; cause | `explain_l1.py` filters to original lists without recomputing weights; `bf_reg_build.py` recomputes (read in code); all nine cells differ | cause stated in Section 5.2 and Appendix D; values unchanged; rerun is an author decision |
| Sci M1: Llama "nothing to close" | full-design rows: advantage 0.74 [0.31, 1.20], closure 0.14 [-0.09, 0.38] | text now says the ordered account does not hold for position on Llama |
| Sci B4: S5, P2 (frozen pair), P4, joint criterion missing | values in claims registry | rows added to Tables 4 and 6; tests defined in Appendix D |
| Sci B5: wrong statement of which lists are used | specifications | Appendix A and Figure 2 caption state the support |
| Sci M2: independence assumption; formula | tasks come from three families (METHODOLOGY 0.10) | formula corrected to a mean; bias direction stated; Limitations |
| Sci M4: "registered" used for frozen analyses | specifications say "not registered" | relabelled in Figure 2, Appendices E and G |
| Sci M5 / Ed M8 / Fig M5: transfer overstated on Llama | before-side gain 3.05 [1.62, 4.66] | "better on the after side than the before side" |
| Sci M6: causal verbs | - | "account for", "overlaps with", heading as a question |
| Sci M8: risk-level control uses the same pools' outcomes | spec calls it generation-assisted | stated in Section 7.3; abstract says "measured compliance" |
| Sci B1 (part): Limitations said only B2 vs H2 was registered | K10_TEST_PRESPEC lists more | sentence corrected; TODO in Section 3.2 |
| Ed M1: own-state qualification absent | plan section 9.3 | one sentence each in introduction and discussion, no numbers |
| Ed M2: abstract mixes baselines | - | "over the plain baseline" |
| Ed M3: decompositions confusable | - | explicit contrast in Section 7.1; Section 7.3 no longer equates them |
| Ed M4, M5, M7, M9, M10, M12, M13 | - | factor triplets written out, unit reference added, method of 6.1 stated, Gemma-9B values given, quotation caveat harmonized, "replace" and "slot" standardized, "same linear heads" |
| Ed B2: Appendix D cited for boundary and neighbor results | - | rows added to Table 4 |
| Fig M1: models by colour only | greyscale pages | marker shapes per model |
| Fig M2, M7, M8, M10, M11 | - | legend and caption wording; Llama interval noted; row renamed; Figure 5 caption softened; share caveat in Table 4 |
| Fig: Figure 5 earns its space least | - | moved to Appendix G |
| Cit: azaria2023internal not "before generation"; chen2024sifo not a position-bias result; qin2024infobench is decomposition | abstracts | sentences reworded; chen2024sifo no longer cited |
| Sci M3: title wider than the evidence | - | title now names "a text baseline" |

## Accepted, needs the author (not done)

- Sci B1: the registered family includes B1 to H1 and attention-based predictors; on NLL the attention predictor
  beats the probe on two models. Attention was removed by the owner on 2026-12-02 after held-out results were seen.
  Not reporting it is selective reporting under the ACL ethics policy. Needs a decision and an appendix table.
- Sci B3: rerun the held-out split (and S1 to S4) with recomputed weights as a logged correction.
- Sci M7: more than twenty frozen specifications were run on the 22 held-out pools; the paper reports four. An
  appendix list of all of them with outcomes is needed.
- Sci M9: reproducibility appendix (hyperparameters, layers, dimensions, compute, licences, absolute metrics,
  calibration, per-type results).
- Ed M6: a real prompt example (needs retrieval from the manifest).
- Ed M14 / Sci B6: reserved sections, TODOs.
- Cit: add URLs and `archivePrefix` to several BibTeX entries; confirm the venue of lugoloobi2026encode.

## Not accepted

- Fig M3 (task strip hides the largest effect): kept, because one shared axis would flatten the three list factors;
  the caption says the scale differs.
- Fig M6 (plot shares, not absolute closure): kept; shares are undefined where the advantage is near zero.

## Not checked

Minor findings in the three long reports were not all worked through. The editorial reviewer could not run
`draft_check.py` on a directory. The citation verifier read 14 papers at abstract level only and could not open
OpenReview.
