#!/usr/bin/env python3
"""Synchronized per-resample draws for the equal-model averages of Figure 4A (owner's request 2026-12-07; POST HOC,
scoring only). Executes pilots/results_page_v2/explain_b2.py exactly as derive_fig4_components.py does (table pair,
2,000 pool resamples, seed 20261203, coefficients read and never written) and captures the per-resample arrays of the
all-types rows. Pools are sorted and the seed is fixed, so resample b draws the same pools for all three models.
Output: paper_acl/derived/avg/draws_b2.npz and the rerun table under paper_acl/derived/avg/b2/.

  MIFE_K10_SPLIT=test MIFE_EXPLAIN_BASE=table MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python paper_acl/tools/derive_model_average_b2.py
"""
import os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "pilots/results_page_v2"
sys.path.insert(0, str(HERE))
assert os.environ.get("MIFE_K10_SPLIT") == "test" and os.environ.get("MIFE_EXPLAIN_BASE") == "table"
src = (HERE / "explain_b2.py").read_text()
edits = [('"arrangement": x["L4"] - x["L3"], "total": x["L4"],',
          '"arrangement": x["L4"] - x["L3"], "total": x["L4"], "context_dependent": x["L4"] - x["L0"],'),
         ('                bt = a[1:][np.isfinite(a[1:])]\n',
          '                bt = a[1:][np.isfinite(a[1:])]\n                if label == "all_types": DRAWS[(gen, c, q)] = np.asarray(a, float); POOLS[gen] = tuple(pools)\n')]
for old, new in edits:
    assert src.count(old) == 1, old
    src = src.replace(old, new)
DRAWS, POOLS = {}, {}
ns = {"__name__": "explain_b2_avg", "__file__": str(HERE / "explain_b2.py"), "DRAWS": DRAWS, "POOLS": POOLS}
exec(compile(src, str(HERE / "explain_b2.py"), "exec"), ns)
out = ROOT / "paper_acl/derived/avg/b2"
out.mkdir(parents=True, exist_ok=True)
ns["OUT"] = out
assert ns["apply_mode"]("test")
ns["main"]()
ps = list(POOLS.values())
assert len(ps) == 3 and all(p == ps[0] and len(p) == 22 for p in ps), "pools differ between models"
keep = ("share_of_signal", "share_of_edge", "captured_B2_of_total", "captured_H2_of_total", "edge_x1e3", "signal_x1e3")
np.savez_compressed(ROOT / "paper_acl/derived/avg/draws_b2.npz", pools=np.array(ps[0]),
                    **{f"{g}|{c}|{q}": v for (g, c, q), v in DRAWS.items() if q in keep})
print("saved", len(DRAWS))
