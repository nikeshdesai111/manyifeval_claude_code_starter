# `explain_l1_test_reweighted.csv`: 160 rows superseded (2026-12-07)

This file is kept exactly as written by the run of 2026-12-06 19:32 EST. 160 of its 3,165 rows did not reproduce in four
independent recomputations and are SUPERSEDED by `explain_l1_test_reweighted_v2.csv`. Use the v2 file.

- Which rows: generator = gemma2b; quantities beginning level_first_, sens_after_level_, level_avgpath_, sens_avgpath_, level_share_
  with suffix `|ti`; factor/subset = position/all, position/k 2-9, position/k 5-7, companion/all. Listed with both values in
  `explain_l1_test_reweighted_v2_changes.csv`.
- Everything else in the file is identical to v2 to 1e-9.
- Cause: not established. See `research_master/METHODOLOGY.md` 2.21a and `results/k10_paper/prespec/CHANGES.md`.
- Check: `.venv/bin/python paper_acl/tools/check_reproducibility.py`.
