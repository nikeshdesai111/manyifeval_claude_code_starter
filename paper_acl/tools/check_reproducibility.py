#!/usr/bin/env python3
"""Regression check for the corrected first-decomposition tables (reads saved tables only).

1. explain_l1_test_reweighted_v2.csv equals each independent rerun on every shared row (est, lo, hi to 1e-9).
2. The rows where the ORIGINAL table differs from v2 are exactly the documented superseded set: 160 rows, Gemma-2B only,
   `|ti` level / sensitivity quantities, in position {all, k 2-9, k 5-7} and companion {all}.
3. explain_p12_test_reweighted.csv and its by-type table equal their rerun.
4. The derived tables reproduce the saved tables they extend.
Exit code 1 on any failure.   .venv/bin/python paper_acl/tools/check_reproducibility.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "pilots/results_page_v2/tables"; D = ROOT / "paper_acl/derived"
K = ["generator", "factor", "subset", "quantity"]
bad = 0


def maxdiff(a, b, key=K):
    m = a.merge(b, on=key, suffixes=("_a", "_b"), validate="one_to_one")
    return len(m), max(float((m[c + "_a"] - m[c + "_b"]).abs().max()) for c in ("est", "lo", "hi")), m


v2 = pd.read_csv(T / "explain_l1_test_reweighted_v2.csv"); orig = pd.read_csv(T / "explain_l1_test_reweighted.csv")
for name, f in (("first rerun", D / "tables/explain_l1_test_reweighted_derived.csv"), ("sensitivity rerun", D / "sens/tables/explain_l1_test_reweighted_derived.csv"),
                ("Gemma-2B repeat", D / "repeat/tables/explain_l1_test_reweighted_derived.csv")):
    if not f.exists():
        print("SKIP (file absent):", name); continue
    n, d, _ = maxdiff(v2, pd.read_csv(f)); ok = d < 1e-9 and n > 0
    print(f"{'ok ' if ok else 'FAIL'} v2 vs {name}: {n} shared rows, max |diff| {d:.1e}"); bad += not ok
n, _, m = maxdiff(orig, v2)
dd = pd.concat([(m[c + "_a"] - m[c + "_b"]).abs() for c in ("est", "lo", "hi")], axis=1).max(axis=1)
ch = m[dd > 1e-9]
cond = (len(ch) == 160 and set(ch.generator) == {"gemma2b"} and ch.quantity.str.endswith("|ti").all()
        and ch.quantity.str.match(r"^(level_first|sens_after_level|level_avgpath|sens_avgpath|level_share)_").all()
        and set(zip(ch.factor, ch.subset)) == {("position", "all"), ("position", "k 2-9"), ("position", "k 5-7"), ("companion", "all")})
print(f"{'ok ' if cond else 'FAIL'} superseded set: {len(ch)} rows differ between the original table and v2"); bad += not cond
lst = pd.read_csv(T / "explain_l1_test_reweighted_v2_changes.csv")
ok = len(lst) == len(ch); print(f"{'ok ' if ok else 'FAIL'} changes file lists {len(lst)} rows"); bad += not ok
for fn in ("explain_p12_test_reweighted.csv", "explain_p12_by_type_test_reweighted.csv"):
    f = D / "repeat_p12" / fn
    if not f.exists():
        print("SKIP (file absent):", fn); continue
    a, b = pd.read_csv(T / fn), pd.read_csv(f)
    num = ["est", "lo", "hi"]; key = [c for c in a.columns if c not in num + ["p_le0"]]
    ok = a.shape == b.shape and (a[key].astype(str).values == b[key].astype(str).values).all() and np.nanmax(np.abs(a[num].values - b[num].values)) < 1e-9
    print(f"{'ok ' if ok else 'FAIL'} {fn}: {len(a)} rows reproduce"); bad += not ok
a, b = pd.read_csv(T / "explain_b2_test_tbl.csv"), pd.read_csv(D / "tables/explain_b2_test_tbl.csv")
n, d, _ = maxdiff(a, b, ["generator", "support", "component", "quantity"]); ok = d < 1e-9 and n == len(a)
print(f"{'ok ' if ok else 'FAIL'} explain_b2_test_tbl.csv: {n} rows reproduce"); bad += not ok
s = pd.read_csv(T / "explain_pos_spec_summary_test_reweighted.csv").merge(pd.read_csv(T / "explain_pos_spec_summary_test_reweighted_v2.csv"), on=["generator", "statement"], suffixes=("_a", "_b"))
ok = (s.replicates_a == s.replicates_b).all() and int(((s.est_a - s.est_b).abs() > 1e-9).sum()) == 1
print(f"{'ok ' if ok else 'FAIL'} decision table: one estimate differs, no decision differs"); bad += not ok
sys.exit(1 if bad else 0)
