"""Inference hygiene (spec PRESPEC_inference_hygiene.md, sha256 005a781a…): per-type jackknife-t + BH + partial pooling,
paired between-model differences, and TOST for "no effect" claims.
Run: MIFE_K10_SPLIT={train,test} MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src:pilots/results_page_v2 \
  .venv/bin/python pilots/results_page_v2/inference_hygiene.py [--selftest | --tost]
Writes tables/hyg_pertype_{split}.csv, hyg_between_{split}.csv, hyg_firstmid_{split}.csv; --tost writes hyg_tost.csv.
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
GENS3 = ["llama", "gemma2b", "gemma9b"]


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def loo_estimates(X):
    """X: (strata, G) pool-level values (NaN = absent). Estimate = mean over strata of the mean over present pools.
    Returns point, leave-one-out estimates for present pools, present mask."""
    S = ~np.isnan(X)
    Xz = np.nan_to_num(X)
    G = X.shape[1]
    W = np.vstack([np.ones(G), 1 - np.eye(G)])
    num, den = W @ Xz.T, W @ S.T.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        e = np.nanmean(np.where(den > 0, num / den, np.nan), axis=1)
    present = S.any(0)
    return e[0], e[1:], present


def jk(point, loo, present):
    th = loo[present]
    g = len(th)
    se = np.sqrt((g - 1) / g * ((th - th.mean()) ** 2).sum())
    return se, g - 1


def tsum(est, se, df, level=0.95):
    t = sst.t.ppf(0.5 + level / 2, df)
    p = 2 * sst.t.sf(abs(est / se), df) if se > 0 else (0.0 if est != 0 else 1.0)
    return est - t * se, est + t * se, p


def eb(est, se):
    """DerSimonian-Laird random effects across items; returns shrunken estimates, posterior SD, mu, tau2."""
    w = 1 / se ** 2
    mu_f = (w * est).sum() / w.sum()
    Q = (w * (est - mu_f) ** 2).sum()
    k = len(est)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (se ** 2 + tau2)
    mu = (ws * est).sum() / ws.sum()
    B = tau2 / (tau2 + se ** 2)
    return mu + B * (est - mu), np.sqrt(B) * se, mu, tau2


def position_tabs(gen, groups):
    from mife.k10paper.ev.position2 import cells, contrasts
    from mife.k10paper.ev.stats import group_table
    _, C, _ = contrasts(cells(gen))
    C["last_first"] = C.last_mid - C.first_mid
    out = {}
    for val in ("last_mid", "last_first", "first_mid"):
        out[val] = group_table(C, [val], ["type_id", "k"], ["task_key", "ctx"])[val].reindex(columns=groups)
    out["first_mid_pooled"] = group_table(C, ["first_mid"], ["k"], ["task_key", "ctx"])["first_mid"].reindex(columns=groups)
    return out


def k1k10_tab(gen, groups):
    from mife.k10paper.ev.common import data
    d = data(gen)
    x = d[d.k.isin([1, 10])].copy()
    x["r"] = x.v / x.n
    rr = x.groupby(["group_id", "rule_id", "type_id", "k"]).r.mean().unstack("k").dropna()
    rr["diff"] = rr[10] - rr[1]
    T = rr.reset_index().groupby(["type_id", "group_id"])["diff"].mean().unstack("group_id").reindex(columns=groups)
    T.index = pd.MultiIndex.from_arrays([T.index, np.zeros(len(T), int)], names=["type_id", "k"])
    return T


def item_rows(tab):
    """tab rows (type_id, k). Yields type, point, loo, present."""
    for t, sub in tab.groupby(level="type_id"):
        p, loo, pr = loo_estimates(sub.to_numpy(float))
        yield t, p, loo, pr


def main():
    from mife.k10paper.ev.paths import SPLIT
    groups = None
    TABS = {}
    for gen in GENS3:
        if groups is None:
            from mife.k10paper.ev.position2 import cells
            groups = sorted(cells(gen).group_id.unique())
        pt = position_tabs(gen, groups)
        TABS[gen] = {"H1a_last_mid": pt["last_mid"], "H1b_last_first": pt["last_first"], "H2_k10_k1": k1k10_tab(gen, groups),
                     "first_mid_pooled": pt["first_mid_pooled"]}
        print(gen, "tabs built", flush=True)
    per, betw, fm = [], [], []
    for table in ("H1a_last_mid", "H1b_last_first", "H2_k10_k1"):
        rows = []
        cache = {}
        for gen in GENS3:
            for t, p, loo, pr in item_rows(TABS[gen][table]):
                se, df = jk(p, loo, pr)
                lo, hi, pv = tsum(p, se, df)
                lo90, hi90, _ = tsum(p, se, df, 0.90)
                cache[(gen, t)] = (p, loo, pr)
                rows.append(dict(split=SPLIT, table=table, generator=gen, type_id=t, est_pp=100 * p, se_pp=100 * se, df=df,
                                 lo=100 * lo, hi=100 * hi, lo90=100 * lo90, hi90=100 * hi90, p_t=pv, n_pools=int(pr.sum())))
        R = pd.DataFrame(rows)
        R["q_bh"] = bh(R.p_t.values)
        for gen in GENS3:
            m = R.generator == gen
            sh, psd, mu, tau2 = eb(R.loc[m, "est_pp"].values, R.loc[m, "se_pp"].values)
            R.loc[m, "eb_pp"] = sh
            R.loc[m, "eb_lo"] = sh - 1.96 * psd
            R.loc[m, "eb_hi"] = sh + 1.96 * psd
            R.loc[m, "eb_mu"] = mu
            R.loc[m, "eb_tau"] = np.sqrt(tau2)
        per.append(R)
        if table == "H1a_last_mid":
            continue
        brow = []
        for a, b in combinations(GENS3, 2):
            for t in sorted(set(R.type_id)):
                if (a, t) not in cache or (b, t) not in cache:
                    continue
                pa, la, ra = cache[(a, t)]
                pb, lb, rb = cache[(b, t)]
                pr = ra | rb
                la = np.where(np.isnan(la), pa, la)
                lb = np.where(np.isnan(lb), pb, lb)
                d, ld = pa - pb, la - lb
                se, df = jk(d, ld, pr)
                lo, hi, pv = tsum(d, se, df)
                brow.append(dict(split=SPLIT, table=table, pair=f"{a}-{b}", type_id=t, diff_pp=100 * d, lo=100 * lo, hi=100 * hi, p_t=pv,
                                 n_pools=int(pr.sum())))
        B_ = pd.DataFrame(brow)
        B_["q_bh"] = bh(B_.p_t.values)
        betw.append(B_)
    for gen in GENS3:
        p, loo, pr = loo_estimates(TABS[gen]["first_mid_pooled"].to_numpy(float))
        se, df = jk(p, loo, pr)
        lo, hi, pv = tsum(p, se, df)
        lo90, hi90, _ = tsum(p, se, df, 0.90)
        fm.append(dict(split=SPLIT, generator=gen, est_pp=100 * p, lo=100 * lo, hi=100 * hi, lo90=100 * lo90, hi90=100 * hi90, p_t=pv))
    P, Bt, F = pd.concat(per), pd.concat(betw), pd.DataFrame(fm)
    P.to_csv(OUT / f"hyg_pertype_{SPLIT}.csv", index=False)
    Bt.to_csv(OUT / f"hyg_between_{SPLIT}.csv", index=False)
    F.to_csv(OUT / f"hyg_firstmid_{SPLIT}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        print(P.groupby(["table", "generator"]).apply(lambda x: pd.Series(dict(sig=(x.q_bh < .05).sum(), pos=((x.q_bh < .05) & (x.est_pp > 0)).sum(),
                                                                               neg=((x.q_bh < .05) & (x.est_pp < 0)).sum()))))
        print(F.round(3).to_string(index=False))


def tost():
    rows = []
    def add(claim, est, lo, hi, margin, unit, ci):
        inside = (lo > -margin) and (hi < margin)
        rows.append(dict(claim=claim, est=est, lo=lo, hi=hi, interval=ci, margin=margin, unit=unit, equivalent=inside,
                         at_most=max(abs(lo), abs(hi))))
    for s in ("test", "train"):
        F = pd.read_csv(OUT / f"hyg_firstmid_{s}.csv").set_index("generator")
        r = F.loc["gemma2b"]
        add(f"Gemma-2B first - middle ({s})", r.est_pp, r.lo90, r.hi90, 1, "pts", "90% jackknife-t")
        P = pd.read_csv(OUT / f"hyg_pertype_{s}.csv")
        P = P[P.table == "H1b_last_first"]
        for gen, t in (("llama", "keywords:forbidden_words"), ("gemma2b", "keywords:forbidden_words"), ("gemma9b", "keywords:forbidden_words"),
                       ("llama", "keywords:letter_frequency"), ("gemma2b", "keywords:letter_frequency"), ("gemma9b", "keywords:letter_frequency"),
                       ("llama", "length_constraints:number_sentences"), ("gemma2b", "length_constraints:number_sentences"), ("gemma9b", "length_constraints:number_sentences"),
                       ("llama", "length_constraints:number_paragraphs"), ("gemma2b", "length_constraints:number_paragraphs"), ("gemma9b", "length_constraints:number_paragraphs"),
                       ("gemma2b", "detectable_format:title"), ("gemma9b", "detectable_format:title"), ("llama", "punctuation:no_comma")):
            r = P[(P.generator == gen) & (P.type_id == t)].iloc[0]
            add(f"{gen} {t.split(':')[1]} last - first ({s})", r.est_pp, r.lo90, r.hi90, 1, "pts", "90% jackknife-t")
    cs = pd.read_csv(OUT / "companion_side.csv")
    for q in cs.quantity.unique():
        if "later_minus_earlier" in q or "k8" in q:
            r = cs[(cs.generator == "llama") & (cs.quantity == q)].iloc[0]
            add(f"llama companion {q} (test)", r.rms_pp, r.lo, r.hi, 1, "pts", "95% bootstrap (conservative)")
    ad = pd.read_csv(HERE / "tables_full" / "append_decomposition_curve_test.csv")
    for _, r in ad[(ad.generator == "llama") & (ad.subset == "former_last")].iterrows():
        add(f"llama rule that was last, {r.transition} (test)", r.effect_pp, r.lo, r.hi, 1, "pts", "95% bootstrap (conservative)")
    cp = pd.read_csv(HERE / "tables_full" / "companion_probe_test.csv")
    cp = cp[(cp.part == "where") & (cp.subset == "weak") & (cp.comparison == "#2") & (cp.metric == "pct_error_reduction")]
    for _, r in cp.iterrows():
        add(f"{r.generator} probe error cut on weak companion pairs (test)", r.est, r.lo, r.hi, 2, "% error cut", "95% bootstrap (conservative)")
    tf = pd.read_csv(HERE.parents[1] / "results/k10_paper/test/tables/eval2_task_family.csv")
    for _, r in tf.iterrows():
        add(f"{r.generator} task family {r.family} (test)", r.effect_pp, r.lo, r.hi, 2, "pts", "95% bootstrap (conservative)")
    at = pd.read_csv(OUT / "append_trend_shape_test.csv")
    r = at[(at.generator == "gemma9b") & (at.quantity == "linear_b")].iloc[0]
    add("gemma9b append linear trend (test)", r.est, r.lo, r.hi, 0.1, "pts per step", "95% bootstrap (conservative)")
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "hyg_tost.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(T.round(3).to_string(index=False))


def selftest():
    rng = np.random.default_rng(0)
    G = 22
    v = rng.normal(0.5, 1, G)
    p, loo, pr = loo_estimates(v[None])
    se, df = jk(p, loo, pr)
    assert np.isclose(se, v.std(ddof=1) / np.sqrt(G)) and df == G - 1
    est = np.array([0, 1, 2, 10.0]); se_ = np.array([1, 1, 1, 5.0])
    sh, psd, mu, tau2 = eb(est, se_)
    assert tau2 > 0 and abs(sh[3] - mu) < abs(est[3] - mu)
    print("selftest ok (jackknife of a mean = one-sample t SE; EB shrinks the noisy item most)")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif "--tost" in sys.argv:
        tost()
    else:
        main()
