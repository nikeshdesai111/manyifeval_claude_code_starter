"""Append effect: clean load curve and where probes win (exploratory; spec: PRESPEC_append_decomposition.md).

Part 1: per-transition mean shift of retained rules (all / rest = slot < k_before / former_last = slot k_before) with
pool-bootstrap CIs, plus OLS slopes of the rest curve (overall x = 2..8, early 2..5, late 5..8).
Part 2: Delta-MSE and % error reduction per comparison on subsets all / former_last / rest / rest_early / rest_late.
Part 3 (rest only): shifts demeaned within (type, transition, slot) [type], + risk decile [type_risk],
+ appended type [type_added_risk]; Delta-MSE, % error reduction, correlation (candidate - comparator).
Strata: transition; levels: task, prompt pair. B = 10,000, seed 20261203. Runs on the Mac:

  cd ~/Documents/manyifeval_difficulty   (difficulty build; TEST only after its prespec)
  for s in train test; do MIFE_DPROBE_SPLIT=$s MIFE_DPROBE_GENS=llama,gemma2b,gemma9b PYTHONPATH=src \
      .venv/bin/python -m mife.difficulty.probe.cards.append_decomposition; done

Writes results/difficulty/probe/cards/append_decomposition_{curve,slopes,probe}_{split}.csv and prints a compact summary.
"""
from __future__ import annotations

import gc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from mife.difficulty.probe.ev import eval2, matches
from mife.difficulty.probe.ev.common import COMPS, GENS, PREDS, data
from mife.difficulty.probe.ev.paths import SPLIT
from mife.difficulty.probe.ev.stats import Boot, estimate, group_table

from mife.difficulty.probe.ev.paths import EVAL_DIR as _EV  # noqa: E402
OUT = _EV / "cards"
warnings.filterwarnings("ignore", category=RuntimeWarning)
LEVELS = ["task_key", "pair_id"]
DCOLS = ["dobs"] + [f"d_{p}" for p in PREDS]
TRS = [f"{k}->{k + 1}" for k in range(1, 9)]
EARLY = [f"{k}->{k + 1}" for k in range(2, 6)]
LATE = [f"{k}->{k + 1}" for k in range(5, 9)]


def append_table(d):
    x, _ = eval2._rates(d)
    a = matches.load("append")
    kb = pd.MultiIndex.from_arrays([a.prompt_before, a.rule_id])
    ka = pd.MultiIndex.from_arrays([a.prompt_after, a.rule_id])
    pb, pa = x.p_obs.reindex(kb).values, x.p_obs.reindex(ka).values
    a["dobs"] = pa - pb
    for p in PREDS:
        a[f"d_{p}"] = x[p].reindex(ka).values - x[p].reindex(kb).values
    assert a.dobs.notna().all() and a[[f"d_{p}" for p in PREDS]].notna().all().all()
    a["former_last"] = a.slot == a.k_before
    base = pd.Series((pa + pb) / 2)
    a["risk_decile"] = pd.qcut(base, 10, labels=False, duplicates="drop").values
    return a, int(a.risk_decile.nunique())


def curve(a, boot, gen):
    """Part 1: per-transition mean shift (pts) per subset, and slopes of the rest curve, from the same replicates."""
    rows, reps = [], {}
    for sub, mask in (("all", np.ones(len(a), bool)), ("rest", ~a.former_last.values), ("former_last", a.former_last.values)):
        tabs = group_table(a[mask], ["dobs"], ["transition"], LEVELS)
        res = estimate(tabs, boot, lambda m: 100 * m["dobs"], strata_mean=False, with_loo=False)
        for tr, r in zip(tabs["dobs"].index, res):
            rows.append(dict(split=SPLIT, generator=gen, subset=sub, transition=tr, effect_pp=r["est"], lo=r["lo"],
                             hi=r["hi"], n_pools=r.get("n_groups")))
        if sub == "rest":
            reps = tabs
    C = pd.DataFrame(rows)
    # slopes of the rest curve over bootstrap replicates (per-transition macro means, then OLS over x)
    T = reps["dobs"].reindex(columns=boot.groups)
    T = T.reindex([t for t in TRS if t in T.index])
    X = T.to_numpy(float)
    S = ~np.isnan(X)
    M = {}
    for kind, W in (("pt", boot.one), ("bt", boot.M)):
        with np.errstate(invalid="ignore", divide="ignore"):
            M[kind] = 100 * (W @ np.nan_to_num(X).T) / (W @ S.T.astype(float))
    xs = np.array([int(t.split("->")[0]) for t in T.index], float)

    def slope(Mx, lo, hi):
        sel = (xs >= lo) & (xs <= hi)
        xx = xs[sel] - xs[sel].mean()
        return (Mx[:, sel] * xx).sum(1) / (xx ** 2).sum()
    srows = []
    for name, f in (("overall_slope_2to9", lambda Mx: slope(Mx, 2, 8)), ("early_slope_2to6", lambda Mx: slope(Mx, 2, 5)),
                    ("late_slope_5to9", lambda Mx: slope(Mx, 5, 8)),
                    ("early_minus_late", lambda Mx: slope(Mx, 2, 5) - slope(Mx, 5, 8))):
        pt, bt = f(M["pt"])[0], f(M["bt"])
        bt = bt[np.isfinite(bt)]
        p = 2 * min((bt <= 0).mean(), (bt >= 0).mean())
        srows.append(dict(split=SPLIT, generator=gen, quantity=name, pp_per_step=pt, lo=np.quantile(bt, 0.025),
                          hi=np.quantile(bt, 0.975), p_boot=max(p, 1 / len(bt))))
    return C, pd.DataFrame(srows)


def demean(A, keys):
    g = A.groupby(keys)[DCOLS].transform("mean")
    Q = A.copy()
    Q[DCOLS] = A[DCOLS].values - g.values
    return Q


def score(D, part, subset, version, boot, gen, with_corr):
    D = D.copy()
    for p in PREDS:
        D[f"se_{p}"] = (D[f"d_{p}"] - D.dobs) ** 2
    cols = [f"se_{p}" for p in PREDS]
    if with_corr:
        D["oo"] = D.dobs ** 2
        for p in PREDS:
            D[f"pp_{p}"] = D[f"d_{p}"] ** 2
            D[f"op_{p}"] = D[f"d_{p}"] * D.dobs
        cols += ["dobs", "oo"] + [f"d_{p}" for p in PREDS] + [f"pp_{p}" for p in PREDS] + [f"op_{p}" for p in PREDS]
    tabs = group_table(D, cols, ["transition"], LEVELS)

    def corr(m, p):
        cov = m[f"op_{p}"] - m[f"d_{p}"] * m["dobs"]
        return cov / np.sqrt((m[f"pp_{p}"] - m[f"d_{p}"] ** 2) * (m["oo"] - m["dobs"] ** 2))
    rows = []
    for cid, comp, cand, _, prim in COMPS:
        base = dict(split=SPLIT, generator=gen, part=part, subset=subset, version=version, comparison=cid,
                    comparator=comp, candidate=cand, primary=prim, n_rows=len(D), n_pools=D.group_id.nunique())
        fns = [("dmse_x1e3", lambda m: 1e3 * (m[f"se_{comp}"] - m[f"se_{cand}"])),
               ("pct_error_reduction", lambda m: 100 * (m[f"se_{comp}"] - m[f"se_{cand}"]) / m[f"se_{comp}"])]
        if with_corr:
            fns += [("corr_candidate", lambda m: corr(m, cand)), ("corr_comparator", lambda m: corr(m, comp)),
                    ("corr_diff", lambda m: corr(m, cand) - corr(m, comp))]
        for name, fn in fns:
            r = estimate(tabs, boot, fn, with_loo=False)
            rows.append({**base, "metric": name, "est": r["est"], "lo": r["lo"], "hi": r["hi"]})
    return rows


def run():
    curves, slopes, probe = [], [], []
    for gen in GENS:
        d = data(gen)
        boot = Boot(sorted(d.group_id.unique()))
        a, nbins = append_table(d)
        del d
        gc.collect()
        c, s = curve(a, boot, gen)
        curves.append(c)
        slopes.append(s)
        tr = a.transition
        rest = ~a.former_last
        for sub, mask in (("all", np.ones(len(a), bool)), ("former_last", a.former_last.values), ("rest", rest.values),
                          ("rest_early", (rest & tr.isin(EARLY)).values), ("rest_late", (rest & tr.isin(LATE)).values)):
            probe += score(a[mask], "where", sub, "raw", boot, gen, with_corr=False)
        R = a[rest.values]
        for version, keys in (("type", ["type_id", "transition", "slot"]),
                              ("type_risk", ["type_id", "transition", "slot", "risk_decile"]),
                              ("type_added_risk", ["type_id", "transition", "slot", "risk_decile", "added_type_id"])):
            probe += score(demean(R, keys), "beyond", "rest", version, boot, gen, with_corr=True)
            gc.collect()
        print(gen, "done; risk bins:", nbins, flush=True)
        del a, R
        gc.collect()
    OUT.mkdir(parents=True, exist_ok=True)
    C, S, P = pd.concat(curves), pd.concat(slopes), pd.DataFrame(probe)
    C.to_csv(OUT / f"append_decomposition_curve_{SPLIT}.csv", index=False)
    S.to_csv(OUT / f"append_decomposition_slopes_{SPLIT}.csv", index=False)
    P.to_csv(OUT / f"append_decomposition_probe_{SPLIT}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 1000):
        print("CURVE (pts)")
        print(C.pivot_table(index=["subset", "transition"], columns="generator", values="effect_pp").round(2).to_string())
        print("CURVE CI")
        print(C[["generator", "subset", "transition", "lo", "hi"]].round(2).to_string(index=False))
        print("SLOPES (rest curve)")
        print(S[["split", "generator", "quantity", "pp_per_step", "lo", "hi", "p_boot"]].round(3).to_string(index=False))
        print("PROBE (#2-#4)")
        show = P[P.comparison.isin(["#2", "#3", "#4"]) & P.metric.isin(["pct_error_reduction", "corr_candidate", "corr_comparator", "corr_diff"])]
        print(show[["split", "generator", "part", "subset", "version", "comparison", "metric", "est", "lo", "hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
