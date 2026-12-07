#!/usr/bin/env python3
"""Scoring-only derived quantity for Figure 4B (author's authorization, 2026-12-06; POST HOC, derived).

Runs pilots/results_page_v2/explain_b2.py with ONE added linear component,
    context_dependent = total - persistent  (= count + slot + companions + arrangement),
so that its signal, captured shares and advantage get intervals from the same paired pool bootstrap (2,000 draws,
seed 20261203) as every other component. The source is executed with that single line inserted; nothing else differs.
No fit; the type slopes are read from the saved coefficient files (apply mode); guards of the frozen script apply.
Output: paper_acl/derived/tables/explain_b2_test[_tbl].csv; every existing row must reproduce the saved table.

  MIFE_EXPLAIN_BASE=table MIFE_K10_SPLIT=test MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src:pilots/results_page_v2 \
      .venv/bin/python paper_acl/tools/derive_fig4_components.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "pilots/results_page_v2"
sys.path.insert(0, str(HERE))
assert os.environ.get("MIFE_K10_SPLIT") == "test"
src = (HERE / "explain_b2.py").read_text()
old = '"arrangement": x["L4"] - x["L3"], "total": x["L4"],'
new = '"arrangement": x["L4"] - x["L3"], "total": x["L4"], "context_dependent": x["L4"] - x["L0"],'
assert src.count(old) == 1
src = src.replace(old, new)
ns = {"__name__": "explain_b2_derived", "__file__": str(HERE / "explain_b2.py")}
exec(compile(src, str(HERE / "explain_b2.py"), "exec"), ns)
out = ROOT / "paper_acl/derived/tables"
out.mkdir(parents=True, exist_ok=True)
ns["OUT"] = out
assert ns["apply_mode"]("test")          # coefficients are read, never written, on held-out pools
ns["main"]()
