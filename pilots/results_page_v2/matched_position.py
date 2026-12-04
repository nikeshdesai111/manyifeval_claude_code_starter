"""Matched-pair position test (spec PRESPEC_matched_position.md, sha256 33b9b1b5…, frozen 2026-12-02T04:19:56Z).
Pairs move only the target; the other rules keep their order. Exploratory, after TEST was opened.
Run: MIFE_K10_SPLIT={test,train} MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/matched_position.py
Writes tables/matched_position_{observed,skill,compare}_{split}.csv
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from mife.k10paper import kdata
from mife.k10paper.ev.common import COMPS, GENS, PREDS, data
from mife.k10paper.ev.matches import load
from mife.k10paper.ev.paths import SPLIT
from mife.k10paper.ev.stats import Boot, estimate, group_table, macro

OUT = Path(__file__).resolve().parent / "tables"
PP = 100.0


def build_pairs():
    """Metadata only: matched pairs (ctx, prompt_a at slot i, prompt_b at slot j)."""
    c = load("position_cells")
    c = c[c.k <= 7]
    PR = kdata._prompt_rules(SPLIT)[["prompt_id", "position", "rule_id"]]
    PR = PR[PR.prompt_id.isin(set(c.prompt_id))]
    seq = PR.sort_values(["prompt_id", "position"]).groupby("prompt_id").rule_id.apply(tuple)
    c = c.assign(seq=c.prompt_id.map(seq))
    c["others"] = [tuple(r for r in s if r != t) for s, t in zip(c.seq, c.rule_id)]
    rows = []
    for (ctx, _), g in c.groupby(["ctx", "others"], sort=False):
        if g.slot.nunique() < 2:
            continue
        g = g.sort_values("slot")
        for (_, a), (_, b) in combinations(g.iterrows(), 2):
            if a.slot == b.slot:
                continue
            rows.append((ctx, a.group_id, a.task_key, a.k, a.rule_id, a.type_id, a.slot, b.slot, a.prompt_id, b.prompt_id))
    P = pd.DataFrame(rows, columns=["ctx", "group_id", "task_key", "k", "rule_id", "type_id", "i", "j", "prompt_a", "prompt_b"])
    P["pair_id"] = P.ctx + "|" + P.i.astype(str) + ">" + P.j.astype(str) + "|" + P.prompt_a
    return P, c


def add_obs_pred(P, x, var):
    ka = pd.MultiIndex.from_arrays([P.prompt_a, P.rule_id])
    kb = pd.MultiIndex.from_arrays([P.prompt_b, P.rule_id])
    P = P.copy()
    P["dobs"] = x.p_obs.reindex(kb).values - x.p_obs.reindex(ka).values
    P["V"] = var.reindex(ka).values + var.reindex(kb).values
    for p in PREDS:
        P[f"d_{p}"] = x[p].reindex(kb).values - x[p].reindex(ka).values
    assert P.dobs.notna().all()
    return P


def averaged_pairs(P, c, x, var):
    """Ordering-averaged slot means for the same (ctx, i, j) as the matched pairs (all orderings of the context)."""
    cc = load("position_cells")
    cc = cc[cc.ctx.isin(set(P.ctx))].copy()
    key = pd.MultiIndex.from_arrays([cc.prompt_id, cc.rule_id])
    cc["p"] = x.p_obs.reindex(key).values
    cc["a2var"] = cc.a ** 2 * var.reindex(key).values
    for p in PREDS:
        cc[f"q_{p}"] = x[p].reindex(key).values
    for col in ["p"] + [f"q_{p}" for p in PREDS]:
        cc[col] = cc.a * cc[col]
    C = cc.groupby(["ctx", "slot"])[["p", "a2var"] + [f"q_{p}" for p in PREDS]].sum()
    A = P.drop_duplicates(["ctx", "i", "j"])[["ctx", "group_id", "task_key", "k", "rule_id", "type_id", "i", "j"]].copy()
    A["pair_id"] = A.ctx + "|" + A.i.astype(str) + ">" + A.j.astype(str)
    ci = C.reindex(pd.MultiIndex.from_arrays([A.ctx, A.i]))
    cj = C.reindex(pd.MultiIndex.from_arrays([A.ctx, A.j]))
    A["dobs"] = cj.p.values - ci.p.values
    A["V"] = cj.a2var.values + ci.a2var.values
    for p in PREDS:
        A[f"d_{p}"] = cj[f"q_{p}"].values - ci[f"q_{p}"].values
    return A


def skill_cols(D):
    for p in PREDS:
        D[f"se_{p}"] = (D[f"d_{p}"] - D.dobs) ** 2
    # residuals after removing the mean within (type, k, i, j), for correlations
    grp = D.groupby(["type_id", "k", "i", "j"])
    D["r_obs"] = D.dobs - grp.dobs.transform("mean")
    for p in ("B2", "H2", "RCAP"):
        D[f"r_{p}"] = D[f"d_{p}"] - grp[f"d_{p}"].transform("mean")
        D[f"xy_{p}"] = D.r_obs * D[f"r_{p}"]
        D[f"yy_{p}"] = D[f"r_{p}"] ** 2
    D["xx"] = D.r_obs ** 2
    D["csq"] = D.dobs ** 2 - D.V
    return D


def summarise(D, boot, gen, design):
    lv = ["task_key", "ctx", "pair_id"]
    vals = [f"se_{p}" for p in PREDS] + ["dobs", "csq", "xx"] + [f"{a}_{p}" for a in ("xy", "yy") for p in ("B2", "H2", "RCAP")]
    tabs = group_table(D, vals, ["k"], lv)
    rows = []

    def add(name, expr, post=None):
        r = estimate(tabs, boot, expr, post=post, with_loo=False)
        rows.append({"generator": gen, "design": design, "quantity": name, "est": r["est"], "lo": r["lo"], "hi": r["hi"]})

    for cid, cmp_, cand, _, _ in COMPS:
        add(f"dmse_{cid}", lambda m, c=cmp_, k=cand: 1e3 * (m[f"se_{c}"] - m[f"se_{k}"]))
    add("errcut_pct_H2_vs_B2", lambda m: 100 * (m["se_B2"] - m["se_H2"]) / m["se_B2"])
    add("errcut_pct_A2_vs_B2", lambda m: 100 * (m["se_B2"] - m["se_RCAP"]) / m["se_B2"])
    corr = lambda m, p: m[f"xy_{p}"] / np.sqrt(m["xx"] * m[f"yy_{p}"])
    add("corr_B2", lambda m: corr(m, "B2"))
    add("corr_H2", lambda m: corr(m, "H2"))
    add("corr_gain_H2_vs_B2", lambda m: corr(m, "H2") - corr(m, "B2"))
    add("corr_gain_A2_vs_B2", lambda m: corr(m, "RCAP") - corr(m, "B2"))
    add("mean_shift_pp", lambda m: PP * m["dobs"])
    add("rms_pp", lambda m: m["csq"], post=lambda r: PP * np.sqrt(np.maximum(r, 0)))
    return rows


def observed_by_slot(D, boot, gen, design):
    tabs = group_table(D, ["dobs"], ["k", "i", "j"], ["task_key", "ctx", "pair_id"])
    res = estimate(tabs, boot, lambda m: PP * m["dobs"], strata_mean=False, with_loo=False)
    idx = list(tabs["dobs"].index)
    return [{"generator": gen, "design": design, "k": k, "i": i, "j": j, "shift_pp": r["est"], "lo": r["lo"], "hi": r["hi"],
             "n_pools": r["n_groups"], "n_pairs": int(((D.k == k) & (D.i == i) & (D.j == j)).sum())}
            for (k, i, j), r in zip(idx, res)]


def first_last_compare(M, A, boot, gen):
    """Pooled first↔last (k = 3..7), matched vs averaged on the same contexts, and the paired difference."""
    fm = M[(M.i == 1) & (M.j == M.k) & (M.k >= 3)]
    fa = A[(A.i == 1) & (A.j == A.k) & (A.k >= 3)]
    tm = group_table(fm, ["dobs"], ["k"], ["task_key", "ctx", "pair_id"])
    ta = group_table(fa, ["dobs"], ["k"], ["task_key", "ctx", "pair_id"])
    out = []
    pm, bm = macro(tm, boot, lambda m: m["dobs"], "point"), macro(tm, boot, lambda m: m["dobs"], "boot")
    pa, ba = macro(ta, boot, lambda m: m["dobs"], "point"), macro(ta, boot, lambda m: m["dobs"], "boot")
    for name, p, b in (("matched", pm, bm), ("averaged", pa, ba), ("matched_minus_averaged", pm - pa, bm - ba)):
        b = b[np.isfinite(b)]
        out.append({"generator": gen, "quantity": f"last_minus_first_{name}", "est": PP * float(np.ravel(p)[0]),
                    "lo": PP * np.quantile(b, 0.025), "hi": PP * np.quantile(b, 0.975)})
    return out


def main():
    P, c = build_pairs()
    print(SPLIT, "matched pairs:", len(P), P.groupby("k").size().to_dict(), flush=True)
    obs, skl, cmpr = [], [], []
    for gen in GENS:
        d = data(gen)
        x = d.set_index(["prompt_id", "rule_id"])
        var = x.p_obs * (1 - x.p_obs) / (x.n - 1)
        boot = Boot(sorted(d.group_id.unique()))
        M = skill_cols(add_obs_pred(P, x, var))
        A = skill_cols(averaged_pairs(P, c, x, var))
        for design, D in (("matched", M), ("averaged_same_contexts", A)):
            for kset, Dk in (("k3-7", D[D.k >= 3]), ("k3-4", D[D.k.isin([3, 4])]), ("k5-7_first_last", D[D.k >= 5]), ("k2", D[D.k == 2])):
                for r in summarise(Dk.copy(), boot, gen, design):
                    r["k_set"] = kset
                    skl.append(r)
            obs += observed_by_slot(D, boot, gen, design)
        cmpr += first_last_compare(M, A, boot, gen)
        print(gen, "done", flush=True)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(obs).to_csv(OUT / f"matched_position_observed_{SPLIT}.csv", index=False)
    S = pd.DataFrame(skl)
    S.to_csv(OUT / f"matched_position_skill_{SPLIT}.csv", index=False)
    pd.DataFrame(cmpr).to_csv(OUT / f"matched_position_compare_{SPLIT}.csv", index=False)
    show = S[(S.k_set == "k3-7") & S.quantity.isin(["dmse_#2", "dmse_#3", "dmse_#4", "errcut_pct_H2_vs_B2", "corr_gain_H2_vs_B2", "mean_shift_pp", "rms_pp"])]
    print(show.round(3).to_string())
    print(pd.DataFrame(cmpr).round(3).to_string())


if __name__ == "__main__":
    main()
