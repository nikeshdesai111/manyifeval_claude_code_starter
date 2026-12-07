#!/usr/bin/env python3
"""Verify that the scoring-only derived reruns reproduce every previously saved quantity.

  .venv/bin/python paper_acl/tools/check_derived.py
Fails if any shared (generator, key, quantity) row differs from the saved table by more than 1e-9 in est, lo or hi.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAIRS = [("paper_acl/derived/tables/explain_l1_test_reweighted_derived.csv", "pilots/results_page_v2/tables/explain_l1_test_reweighted.csv",
          ["generator", "factor", "subset", "quantity"]),
         ("paper_acl/derived/tables/explain_b2_test_tbl.csv", "pilots/results_page_v2/tables/explain_b2_test_tbl.csv",
          ["generator", "support", "component", "quantity"])]
bad = 0
for new, old, key in PAIRS:
    a, b = pd.read_csv(ROOT / new), pd.read_csv(ROOT / old)
    m = b.merge(a, on=key, suffixes=("_saved", "_derived"), how="left", validate="one_to_one")
    miss = int(m.est_derived.isna().sum() - m.est_saved.isna().sum())
    d = max((m[f"{c}_saved"] - m[f"{c}_derived"]).abs().max() for c in ("est", "lo", "hi"))
    extra = len(a) - len(b)
    print(f"{new}: {len(b)} saved rows, {miss} missing in derived, max |difference| {d:.2e}, {extra} added rows")
    bad += (miss != 0) or not (d < 1e-9)
sys.exit(1 if bad else 0)
