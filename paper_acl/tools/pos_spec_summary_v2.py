#!/usr/bin/env python3
"""Decision rules of PRESPEC_position_explanations recomputed with the versioned rerun of the task split
(explain_l1_test_reweighted_v2.csv) in place of explain_l1_test_reweighted.csv (owner's decision, 2026-12-06).

Executes pilots/results_page_v2/explain_pos_spec_summary.py unchanged except for two lines: the L1 input and the output
name. explain_p12_test_reweighted.csv and explain_org_test_reweighted.csv are read as before. Reads tables only.
Writes pilots/results_page_v2/tables/explain_pos_spec_summary_test_reweighted_v2.csv (never the original).
  .venv/bin/python paper_acl/tools/pos_spec_summary_v2.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
f = ROOT / "pilots/results_page_v2/explain_pos_spec_summary.py"
src = f.read_text()
a = 'L1 = pd.read_csv(TB / f"explain_l1_{split}{sfx}.csv")'
b = 'R.to_csv(TB / f"explain_pos_spec_summary_{split}{sfx}.csv", index=False)'
assert src.count(a) == 1 and src.count(b) == 1
src = src.replace(a, 'L1 = pd.read_csv(TB / "explain_l1_test_reweighted_v2.csv")').replace(
    b, 'R.to_csv(TB / "explain_pos_spec_summary_test_reweighted_v2.csv", index=False)')
sys.argv = [str(f), "test", "_reweighted"]
exec(compile(src, str(f), "exec"), {"__name__": "__main__", "__file__": str(f)})
