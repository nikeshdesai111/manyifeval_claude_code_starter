# Review round 3 (2026-12-07): three independent reviewers, blind to each other

Reviewers: (1) scientific and statistical soundness, novelty; (2) narrative, clarity, figures; (3) claim-to-evidence, literature,
submission readiness. Each finding was checked against the PDF, the ledger and the source tables before acting.

## Accepted and fixed
- Abstract / intro / discussion: cross-model sentence narrowed to "most of the gain on individual violations"; own-state part stated.
- 5.1.1: capture now quoted on the figure's denominator; task-specific share given as a range (a third to two-thirds, by estimator);
  "nearly disappears" restricted (Gemma-9B; Gemma-2B keeps a small advantage; Llama depends on the estimator); "smaller task-specific
  part" corrected (larger on Llama for position); Gemma-2B's negative task-specific appending cell restored.
- 5.1.3: "after and not before" -> "after better than before" (before-side gain is positive on Llama); causal wording removed;
  quotation shares stated per model and factor (Gemma-9B position about seven-tenths; Llama spread over quotation and title).
- 5.1.2: training-pool status stated in the sentence; held-out strength-ordering sentence restored.
- 5.2.1: frozen P1 quoted for the original pair; +T shown as post hoc; centering caveat added (also Appendix C.6, Limitations).
- 5.2.2: compliance-alone described as a consistency check; noise of the 5/10/0% figure stated.
- 5.2.3: bullet-count wording matched to held-out curves and training failure modes; organisation closure given with its interval.
- Section 6: Llama's overall shifts added; appendix sentence on position corrected.
- Captions: evidence tags on every main exhibit; list sets named in Table 2 and Figure 2; two wrong cross-references fixed.
- Figures 2A and 4A: the strips now say what is averaged; the self-contradictory wording is gone.
- Appendix C: p-value convention of both scripts; jackknife-t intervals for the registered comparisons; no finite-group correction in
  the second decomposition.

## Not applied, with reasons
- Stronger text baseline; attention result in the main text: outside the author's stated scope (documented in SCOPE_NOTE.md).
- Cut Section 7; single-column Table 1 with one pair; main-text cross-model table: contrary to the author's decisions.
- Null simulation of the centering artifact; bound on rho; BCa intervals: new analyses, not run without approval.
- Renaming B2/H2; recolouring Figure 5 and the probe colour: deferred to the visual-polish stage.
- Citation records the reviewer could not vouch for (rocchetti2026follow, purpura2026mosaic, fu2026scaling, lugoloobi2026encode,
  qi2026interference, ashok2025predict): need verification against the sources; no external lookup was made.

## Scores given by the reviewers (before fixes)
Soundness 3/5, overall 2.5/5; clarity 2.5/5; figures 3/5. Claim audit: about 130 prose claims checked, 13 wrong or overstated
(all addressed above); 1,341 ledger numbers recomputed, no mismatch.
