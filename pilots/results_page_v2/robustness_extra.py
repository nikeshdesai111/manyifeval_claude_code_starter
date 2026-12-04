"""Robustness additions for the results page (2026-12-01 audit, results/k10_paper/ROBUSTNESS_AUDIT_2026-12-01.md).
Post hoc / exploratory: computed after TEST was opened, on saved TEST labels and frozen-refit predictions. Nothing frozen
changes. Same 22-pool paired bootstrap (10,000 draws, seed 20261203) as everywhere else.

(a) k1_k10_paired: per rule type, the paired change in violation rate from alone (k = 1) to among 10 rules (k = 10).
    Pairing unit = exact rule within a pool (rate averaged over the pool's tasks and orderings at each k); equal weight
    per rule within pool, then per pool.
(b) companion_side: noise-adjusted companion RMS when the swapped companion is earlier vs later than the target, and
    the paired difference (later - earlier); plus RMS at k = 8 minus k = 2 (does the effect shrink with k?).
(c) auroc_within_type: AUROC computed within each rule type, then averaged over the 15 types with equal weight
    (macro), for every predictor, and the gains for comparisons #1-#8. This removes between-type base-rate differences,
    which pooled AUROC rewards.
Writes pilots/results_page_v2/tables/{k1_k10_paired,companion_side,auroc_within_type,auroc_within_type_gain}.csv.
Run: MIFE_K10_SPLIT=test MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/robustness_extra.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mife.k10paper import kdata
from mife.k10paper.ev.common import COMPS, GENS, PREDS, data
from mife.k10paper.ev.eval1 import S1
from mife.k10paper.ev.matches import load
from mife.k10paper.ev.paths import SPLIT
from mife.k10paper.ev.stats import Boot, group_table, macro, summarize

OUT = Path(__file__).resolve().parent / "tables"
assert SPLIT == "test"


def q(b):
    b = b[np.isfinite(b)]
    return np.quantile(b, 0.025), np.quantile(b, 0.975)


def k1_k10(gen, d, boot):
    x = d[d.k.isin([1, 10])].copy()
    x["r"] = x.v / x.n
    rr = x.groupby(["group_id", "rule_id", "type_id", "k"]).r.mean().unstack("k").dropna()
    rr["diff"] = rr[10] - rr[1]
    rr = rr.reset_index()
    rows = []
    for t, s in rr.groupby("type_id"):
        tab = s.groupby("group_id")[["diff", 1, 10]].mean().T  # rows = quantity, cols = pools
        X = tab.reindex(columns=boot.groups).to_numpy(float)
        S = ~np.isnan(X)
        pt = (boot.one @ np.nan_to_num(X).T) / (boot.one @ S.T)
        bt = (boot.M @ np.nan_to_num(X).T) / (boot.M @ S.T)
        lo, hi = q(bt[:, 0])
        rows.append({"generator": gen, "type_id": t, "k1_pct": 100 * pt[0, 1], "k10_pct": 100 * pt[0, 2],
                     "diff_pp": 100 * pt[0, 0], "lo": 100 * lo, "hi": 100 * hi, "n_pools": int(S[0].sum()),
                     "n_rules": len(s)})
    return rows


def companion_side(gen, d, boot):
    x = d.set_index(["prompt_id", "rule_id"])
    var = x.p_obs * (1 - x.p_obs) / (x.n - 1)
    c = load("companion_pairs")
    ka = pd.MultiIndex.from_arrays([c.prompt_a, c.rule_id])
    kb = pd.MultiIndex.from_arrays([c.prompt_b, c.rule_id])
    c["csq"] = (x.p_obs.reindex(kb).values - x.p_obs.reindex(ka).values) ** 2 - var.reindex(ka).values - var.reindex(kb).values
    lv = ["task_key", "ctx", "cmp_id"]
    rows = []

    def rms_arrays(sub, strata):
        tabs = group_table(sub, ["csq"], strata, lv)
        f = lambda m: m["csq"]
        pt = macro(tabs, boot, f, "point")
        bt = macro(tabs, boot, f, "boot")
        return 100 * np.sqrt(np.maximum(pt, 0)), 100 * np.sqrt(np.maximum(bt, 0))

    pe, be = rms_arrays(c[c.relative_order == "earlier"], ["k"])
    pl, bl = rms_arrays(c[c.relative_order == "later"], ["k"])
    for name, p, b in (("earlier", pe, be), ("later", pl, bl), ("later_minus_earlier", pl - pe, bl - be)):
        lo, hi = q(b)
        rows.append({"generator": gen, "quantity": name, "rms_pp": float(np.ravel(p)[0]), "lo": lo, "hi": hi,
                     "p_boot": float(2 * min((b <= 0).mean(), (b >= 0).mean())) if "minus" in name else np.nan})
    p2, b2 = rms_arrays(c[c.k == 2], ["k"])
    p8, b8 = rms_arrays(c[c.k == 8], ["k"])
    b = b8 - b2
    lo, hi = q(b)
    rows.append({"generator": gen, "quantity": "k8_minus_k2", "rms_pp": float(np.ravel(p8 - p2)[0]), "lo": lo, "hi": hi,
                 "p_boot": float(2 * min((b <= 0).mean(), (b >= 0).mean()))})
    return rows


def auroc_within(gen, d, boot):
    gix = {g: i for i, g in enumerate(boot.groups)}
    gi = d.group_id.map(gix).values
    v, n = d.v.values.astype(float), d.n.values.astype(float)
    types = sorted(d.type_id.unique())
    preds = PREDS + ["REF_structure"]
    per = {p: {"pt": [], "bt": []} for p in preds}
    trows = []
    for t in types:
        m = (d.type_id == t).values
        for p in preds:
            s = S1(d[p].values[m], v[m], n[m], gi[m], boot.G)
            a_pt, a_bt = s.m(boot.one)["auroc"][0], s.m(boot.M)["auroc"]
            per[p]["pt"].append(a_pt)
            per[p]["bt"].append(a_bt)
            trows.append({"generator": gen, "type_id": t, "predictor": p, "auroc": a_pt})
    mac = {p: (np.nanmean(per[p]["pt"]), np.nanmean(np.vstack(per[p]["bt"]), axis=0)) for p in preds}
    rows = []
    for p in preds:
        lo, hi = q(mac[p][1])
        rows.append({"generator": gen, "row": p, "macro_auroc": mac[p][0], "lo": lo, "hi": hi})
    for cid, cmp_, cand, lab, prim in COMPS:
        pt = mac[cand][0] - mac[cmp_][0]
        bt = mac[cand][1] - mac[cmp_][1]
        lo, hi = q(bt)
        tp = np.array(per[cand]["pt"]) - np.array(per[cmp_]["pt"])
        tb = np.vstack(per[cand]["bt"]) - np.vstack(per[cmp_]["bt"])  # (types, B)
        tsig = int(sum(np.nanquantile(tb[i], 0.025) > 0 for i in range(len(types))))
        rows.append({"generator": gen, "row": cid, "macro_auroc": pt, "lo": lo, "hi": hi,
                     "types_higher": int((tp > 0).sum()), "types_sig_higher": tsig})
    return rows, trows


def main():
    A, C, U, UT = [], [], [], []
    for gen in GENS:
        d = data(gen)
        boot = Boot(sorted(d.group_id.unique()))
        A += k1_k10(gen, d, boot)
        C += companion_side(gen, d, boot)
        r, t = auroc_within(gen, d, boot)
        U += r
        UT += t
        print(gen, "done", flush=True)
    OUT.mkdir(exist_ok=True)
    for name, rows in (("k1_k10_paired", A), ("companion_side", C), ("auroc_within_type_gain", U), ("auroc_within_type", UT)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    print(pd.DataFrame(C).round(3).to_string())
    print(pd.DataFrame(U).round(4).to_string())


if __name__ == "__main__":
    main()
