# Deviation from PRESPEC_task_extras.md, part A (2026-12-02, before any TEST run of part A)

The TRAIN run of part A chose the largest penalty of the pre-specified grid {1, 10, ..., 10^5} for 86 of 90
type x model x feature-set fits (the others chose 10^2 to 10^4), and the pooled out-of-fold R² of the text features was negative in
every model, i.e. the grid was too narrow and the comparison was penalty-limited. Saved as
`tables/partA_decode_awk_train_attempt1_grid1e5.csv` and `tables/partA_penalties_train_attempt1_grid1e5.csv`.

Change: the grid becomes {1, 10, ..., 10^9} (the K10 probe recipe searches up to 10^7 and expands a boundary choice);
everything else in part A is unchanged. If a fit still chooses 10^9, it is reported as boundary-limited. Part A is
rerun on TRAIN with the new grid and only then on TEST. Parts B and C are unaffected. Logged in
results/k10_paper/prespec/CHANGES.md; the sha256 of this file is in DEVIATION_partA_grid_2026-12-02.sha256.
