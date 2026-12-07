# Codex change log for Claude

## 2026-12-06 — Abstract replacement

- Replaced the working abstract in `latex/sections/00_abstract.tex` with the author's supplied wording. The percentages and ranges are now literal values in the abstract.
- Rebuilt `latex/main.pdf` from `latex/main.tex` with Tectonic. The build completed with TeX typesetting warnings.
- This was an editorial change. The empirical claims in the new text were supplied by the author and were not independently revalidated.

## 2026-12-06 — Abstract opening metric

- Changed the opening sentence to report average per-instruction violation rates for prompts with one versus ten instructions. The ranges (13–26% and 26–46%) span the three models and use the existing number macros from the introduction.
- Checked the endpoints against the rule_violation_rate rows in results/k10_paper/test/tables/failure_by_k.csv and rebuilt latex/main.pdf with Tectonic.

## 2026-12-06 — Table 2 error reductions

- Updated tables_src/make_tables.py, regenerated latex/tables/overview.tex, revised the caption in latex/sections/04_results.tex, and rebuilt latex/main.pdf.
- Kept all three models and both predictor pairs. Added relative MSE reduction alongside absolute MSE difference, RMS, and captured share. The denominator is the unrounded noise-adjusted signal mean square times one minus baseline captured share, using the same contrasts as the numerator.
- The full-width table compiled without an overfull box warning. The caption distinguishes uncertainty on the paired differences from the relative point estimates.

## 2026-12-06 — Figures 2–4 publication layout

- Applied K-Dense's Scientific Visualization skill to the full-width main figures. Updated fig2_list.py, fig3_transfer.py, and fig4_task_split.py under figures_src, regenerated the corresponding PDF/PNG assets, clarified the captions in latex/sections/04_results.tex, and rebuilt latex/main.pdf.
- Shortened headings and row labels, increased vertical space for model groups, separated transfer labels from ticks, and represented an undefined gap-closure ratio with text alone. Figure 4's abbreviated labels retain the frozen and corrected estimates. Data, denominators and intervals come from the original scripts and saved tables.
- Inspected a combined render of the three figures. Figures 2 and 4 use additional vertical space for their grouped comparisons.

## 2026-12-06 — Figure palette consistency

- Deepened the shared teal and darkened the Figure 1 baseline label. Figure 3 now uses filled and outlined bars for after/before swaps. Aligned the appendix colors for averaged effects, uncaptured shares, natural responses and isolated compliance with the main figures.
- Rebuilt the affected figures and manuscript, expanded the appendix list chart to separate its labels, and rendered grayscale previews of Figures 1–4 for inspection. Numerical inputs are unchanged.

## 2026-12-06 — Natural responses in Figure 4C and appendix

Changed the shared natural-response fill to muted blue (#365E8D) and the legend label to “Natural responses” in fig4_task_split.py and fig5_explain.py. Regenerated both plots and rebuilt latex/main.pdf.

## 2026-12-06 — Revised abstract

Replaced the abstract in latex/sections/00_abstract.tex with the author's supplied wording, including the 3.2–5.2 percentage-point AUROC range and revised interpretation of the decomposition results. Rebuilt latex/main.pdf and checked the new wording in the compiled PDF.

## 2026-12-06 — Related work revision

Rewrote latex/sections/02_related_work.tex after the literature audit. The three paragraphs trace multi-instruction behavior, pre-generation prediction, and the comparison of forecast errors on matched changes. Added references for Qi et al. and Fu et al. in latex/refs.bib. Rebuilt latex/main.pdf and verified the new section and bibliography entries.

## 2026-12-06 — Manuscript spacing

Set run-in headings to natural interword spacing in latex/main.tex. The ACL paragraph style still controls heading weight and placement. This fixes the stretched “Multi-instruction behavior” heading and applies to run-in headings throughout the paper. Placed the two appendix bullet-count figures side by side in latex/sections/A_appendix.tex, retaining their individual captions and labels. Rebuilt the 20-page PDF and inspected both repaired layouts. The build reported no overfull boxes.

## 2026-12-06 — Author's related-work wording

Replaced the three Related Work paragraphs in latex/sections/02_related_work.tex with the author's supplied wording. Used the existing ACL run-in headings and bibliography keys. Rebuilt latex/main.pdf and verified the revised paragraphs in the PDF.

## 2026-12-06 — Author block

Added Nikesh Desai, Abhimanyu Sharma, and Yijie Guo in the supplied order, with a shared University of Pennsylvania affiliation, grouped email addresses, and an equal-contribution note. Switched latex/main.tex to ACL preprint mode to show the names and rebuilt latex/main.pdf. The ACL review option provides the anonymous title block.

## 2026-12-06 — Author block update

Removed the equal-contribution line from the title block and rebuilt the named PDF. Verified the three names, shared affiliation, and grouped emails on page one.

## 2026-12-06 — Paper title

Updated the title to “Beyond Predicting Instruction Violations: Understanding the Hidden-State Advantage in Multi-Instruction Following” and rebuilt the named PDF.

## 2026-12-06 — Title revision

Changed the title to “Anticipating Instruction Violations Before Generation: Understanding the Advantage of Hidden-State Probes” and verified it in the rebuilt PDF.
