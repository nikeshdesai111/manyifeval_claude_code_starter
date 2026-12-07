#!/usr/bin/env python3
"""Diagnostic for the Gemma-2B `|ti` rows of explain_l1_test_reweighted.csv that do not reproduce (2026-12-06).
Point estimates only (no bootstrap) of explain_l1's position quantities for one model, under the as-run weights
(full-design weights kept after restricting to original lists) and the corrected weights. Reads predictions; fits nothing.
  MIFE_K10_SPLIT=test MIFE_K10_GENS=gemma2b PYTHONPATH=src:pilots/results_page_v2 .venv/bin/python paper_acl/tools/diag_l1_point.py
"""
import sys
import numpy as np, pandas as pd
import explain_guard; explain_guard.require_named("test", "PRESPEC_position_explanations")
import encompassing as ENC, explain_nested as NS, explain_l1 as M
from mife.k10paper.ev import common
gen = common.GENS[0]
d = M.add_hybrids(NS.load_preds(gen, [M.TXT, M.PRB]))
print("rows", len(d), "NaN in hybrids", {c: int(d[c].isna().sum()) for c in M.HY}, "dtype", {c: str(d[c].dtype) for c in [M.TXT, M.PRB, "HYA2"]})
orig_lists = set(d.subset_id[d.is_original])
ENC.PREDS, ENC.COMPS = M.PREDS, []
orig = common.data
common.data = lambda g, _d=d: _d
F = ENC.build(gen)
common.data = orig
D0 = F["position"][0]
keep = D0.pair_id.str.split("|", expand=True)[2].isin(orig_lists).values
out = []
for label, D in (("as_run", D0[keep].copy()), ("corrected", D0[keep].copy().assign(w=lambda x: ENC.hier_weights(x, "k", ["task_key", "ctx", "pair_id"])))):
    p = D.pair_id.str.split("|", expand=True)
    D["triplet"] = p[0] + "|" + p[2] + "|" + p[3] + "|" + p[4]
    D["cellQ"] = p[0] + "|" + p[3] + "|" + D.k.astype(str) + "|" + p[4]; D["cellP"] = D.cellQ + "|" + p[1]
    D = D[D.triplet.map(D.groupby("triplet").task_key.nunique()) == 3]
    groups = sorted(D.group_id.unique()); m = np.ones((1, len(groups)))
    print(label, "NaN x_ columns", {c: int(D[c].isna().sum()) for c in D.columns if c.startswith("x_") and D[c].isna().any()})
    for sn, Ds in {"all": D, "k 2-4": D[D.k <= 4], "k 5-7": D[(D.k >= 5) & (D.k <= 7)], "k 8-9": D[(D.k >= 8) & (D.k <= 9)]}.items():
        L = NS.Lin(Ds, M.PREDS, {"T": Ds.triplet.values, "P": Ds.cellP.values, "Q": Ds.cellQ.values}, groups)
        q = M.quantities(L.get(m), True)
        for k_ in ("sens_avgpath_specific_x1e3|ti", "level_first_total_x1e3|ti", "sens_avgpath_specific_x1e3|list", "advantage_specific_x1e3|tbl"):
            out.append(dict(weights=label, subset=sn, quantity=k_, point=float(q[k_][0])))
o = pd.DataFrame(out)
T = "pilots/results_page_v2/tables/"
for label, fn in (("as_run", "explain_l1_test.csv"), ("corrected", "explain_l1_test_reweighted.csv")):
    s = pd.read_csv(T + fn); s = s[(s.generator == gen) & (s.factor == "position")][["subset", "quantity", "est"]]
    x = o[o.weights == label].merge(s, on=["subset", "quantity"])
    x["diff"] = x.point - x.est
    print(label, "vs saved", fn); print(x.round(5).to_string(index=False))
