#!/usr/bin/env python3
"""Synchronized per-resample draws for the equal-model averages of Figure 2 (owner's request 2026-12-07; POST HOC,
scoring only; no fit, no frozen file touched).

Runs paper_acl/tools/derive_fig2_components.py unchanged (held-out original lists, corrected weights, 10,000 pool
resamples, seed 20261203) and captures, for subset 'all', the per-resample arrays that script already computes. The 22
held-out pools are sorted identically for every model and the resampling matrix depends only on the seed and the number
of pools, so resample b draws the same pools for all three models. Output: paper_acl/derived/avg/draws_l1.npz
(key = generator|factor|quantity; element 0 = point estimate, 1.. = resamples) and the rerun table under
paper_acl/derived/avg/tables/ (must equal paper_acl/derived/sens/tables/, checked by model_average.py).

  MIFE_K10_SPLIT=test MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python paper_acl/tools/derive_model_average_l1.py
"""
import os, runpy, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pilots/results_page_v2"))
os.environ["DERIVE_OUT"] = "paper_acl/derived/avg"
(ROOT / "paper_acl/derived/avg/tables").mkdir(parents=True, exist_ok=True)
import explain_nested as NS  # noqa: E402

KEEP = ("share_of_signal_", "captured_general_of_total|", "captured_specific_of_total|", "uncaptured_of_total|",
        "advantage_general", "advantage_specific", "advantage_avg", "advantage_dep", "advantage_total", "advantage_change_",
        "signal_total", "signal_general", "signal_specific")
CALLS, GROUPS = [], []
_sum, _Lin = NS.summarise, NS.Lin


def summarise(q, jk=None):
    CALLS.append({k: np.asarray(v, float) for k, v in q.items() if k.startswith(KEEP)})
    return _sum(q, jk)


class Lin(_Lin):
    def __init__(self, D, preds, st, groups):
        GROUPS.append(tuple(groups))
        super().__init__(D, preds, st, groups)


NS.summarise, NS.Lin = summarise, Lin
runpy.run_path(str(ROOT / "paper_acl/tools/derive_fig2_components.py"), run_name="__main__")

gens = os.environ["MIFE_K10_GENS"].split(",")
order = [(g, f, s) for g in gens for f, n in (("position", 5), ("append", 1), ("companion", 1)) for s in range(n)]
assert len(CALLS) == len(order) == len(GROUPS), (len(CALLS), len(order))
out, pools = {}, None
for (g, f, s), q, grp in zip(order, CALLS, GROUPS):
    if s:        # position subsets other than 'all'
        continue
    pools = pools or grp
    assert grp == pools and len(grp) == 22, "pools differ between models or factors: resamples would not be synchronized"
    for k, v in q.items():
        out[f"{g}|{f}|{k}"] = v
np.savez_compressed(ROOT / "paper_acl/derived/avg/draws_l1.npz", pools=np.array(pools), **out)
print("saved", len(out), "arrays; pools", len(pools))
