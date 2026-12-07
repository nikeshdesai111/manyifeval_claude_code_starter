#!/usr/bin/env python3
"""Diagnostic 2 for the non-reproducing Gemma-2B `|ti` rows: point estimates per count k (corrected weights) of the
ti-hybrid quantities and of the raw error components, to locate the discrepancy and test hypotheses. Fits nothing.
  MIFE_K10_SPLIT=test MIFE_K10_GENS=gemma2b PYTHONPATH=src:pilots/results_page_v2 .venv/bin/python paper_acl/tools/diag_l1_byk.py
"""
import numpy as np, pandas as pd
import explain_guard; explain_guard.require_named("test", "PRESPEC_position_explanations")
import encompassing as ENC, explain_nested as NS, explain_l1 as M
from mife.k10paper.ev import common
gen = common.GENS[0]
d = M.add_hybrids(NS.load_preds(gen, [M.TXT, M.PRB]))
print("prompt-rule rows by k among original prompts:", d[d.is_original].groupby("k").size().to_dict())
# how different are the ti-level and list-level hybrids, by k?
for k_, x in d[d.is_original].groupby("k"):
    print(k_, "mean|HYA2-TXT|", round(float((x.HYA2 - x[M.TXT]).abs().mean()), 5), "mean|HYA2-HYA|", round(float((x.HYA2 - x.HYA).abs().mean()), 5),
          "n", len(x), "extreme p (<1e-5 or >1-1e-5): TXT", int(((x[M.TXT] < 1e-5) | (x[M.TXT] > 1 - 1e-5)).sum()), "PRB", int(((x[M.PRB] < 1e-5) | (x[M.PRB] > 1 - 1e-5)).sum()))
orig_lists = set(d.subset_id[d.is_original])
ENC.PREDS, ENC.COMPS = M.PREDS, []
orig = common.data; common.data = lambda g, _d=d: _d
F = ENC.build(gen); common.data = orig
D = F["position"][0]
D = D[D.pair_id.str.split("|", expand=True)[2].isin(orig_lists).values].copy()
D["w"] = ENC.hier_weights(D, "k", ["task_key", "ctx", "pair_id"])
p = D.pair_id.str.split("|", expand=True)
D["triplet"] = p[0] + "|" + p[2] + "|" + p[3] + "|" + p[4]
D["cellQ"] = p[0] + "|" + p[3] + "|" + D.k.astype(str) + "|" + p[4]; D["cellP"] = D.cellQ + "|" + p[1]
D = D[D.triplet.map(D.groupby("triplet").task_key.nunique()) == 3]
groups = sorted(D.group_id.unique()); m = np.ones((1, len(groups)))
rows = []
for k_ in range(2, 11):
    Ds = D[D.k == k_]
    L = NS.Lin(Ds, M.PREDS, {"T": Ds.triplet.values, "P": Ds.cellP.values, "Q": Ds.cellQ.values}, groups)
    q = L.get(m); W = q["W"][0]
    e = {pp: float((q[("raw", pp)] - q[("raw", "N")])[0] / W) for pp in M.PREDS}
    sig = float((q[("raw", "y")] - q[("raw", "N")])[0] / W)
    rows.append(dict(k=k_, n=len(Ds), signal=1e3 * sig, **{f"err_{pp}": 1e3 * v for pp, v in e.items()},
                     level_first_ti=1e3 * (e[M.TXT] - e["HYA2"]), sens_first_ti=1e3 * (e[M.TXT] - e["HYB2"])))
o = pd.DataFrame(rows).round(4)
print(o.to_string(index=False))
s = pd.read_csv("pilots/results_page_v2/tables/explain_l1_test_reweighted.csv"); s = s[(s.generator == gen) & (s.factor == "position")].set_index(["subset", "quantity"]).est
for sub, ks in (("k 2-4", [2, 3, 4]), ("k 5-7", [5, 6, 7]), ("k 8-9", [8, 9])):
    x = o[o.k.isin(ks)]
    print(sub, "level_first_total|ti now", round(x.level_first_ti.mean(), 4), "saved", round(s[(sub, "level_first_total_x1e3|ti")], 4),
          "| sens_first now", round(x.sens_first_ti.mean(), 4), "saved", round(s[(sub, "sens_first_total_x1e3|ti")], 4),
          "| implied saved err_HYA2 sum minus now (x3):", round(3 * (x.level_first_ti.mean() - s[(sub, "level_first_total_x1e3|ti")]), 4),
          " err_HYB2:", round(3 * (x.sens_first_ti.mean() - s[(sub, "sens_first_total_x1e3|ti")]), 4))
