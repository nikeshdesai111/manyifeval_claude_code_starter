"""Registered Evaluation 1 and 2 (mife.k10paper.ev.run_all, unchanged) scored on the table-augmented pair.

Requires MIFE_EXPLAIN_BASE=table. "B2" and "H2" in the output are B2+T and H2+T (explain_base.py); only comparison #2 and
the two predictors are evaluated. Tables go to results/k10_paper/explain/registered_tbl/<split>/tables; the frozen
results/k10_paper/tables and results/k10_paper/test/tables trees are not written.
  MIFE_EXPLAIN_BASE=table MIFE_K10_SPLIT=train MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/explain_registered_tbl.py
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import explain_base as XB
assert XB.TABLE, "set MIFE_EXPLAIN_BASE=table"
from mife.k10paper.ev import common
from mife.k10paper.ev.paths import SPLIT
c2 = [c for c in common.COMPS if c[0] == "#2"]
common.PREDS[:] = ["B2", "H2"]
common.COMPS[:] = c2
XB.install()
from mife.k10paper.ev import run_all
run_all.data = common.data
run_all.T = HERE.parents[1] / "results" / "k10_paper" / "explain" / "registered_tbl" / SPLIT / "tables"
print("writing", run_all.T, flush=True)
run_all.main()
