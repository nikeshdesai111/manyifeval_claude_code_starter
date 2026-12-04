"""Additive companion model (spec PRESPEC_companion_additive.md, sha256 c56ca1c1…). Exploratory.
Run: MIFE_K10_SPLIT={train,test} MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src .venv/bin/python pilots/results_page_v2/companion_additive.py [--selftest]
Writes tables/companion_additive_{theta,additivity,compare}_{split}.csv
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
B, SEED = 10_000, 20261203


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return p
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def components(lo, hi, nodes):
    parent = {n: n for n in nodes}
    def f(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in zip(lo, hi):
        parent[f(a)] = f(b)
    roots = pd.Series({n: f(n) for n in nodes})
    big = roots.value_counts().idxmax()
    return set(roots[roots == big].index)


def fit_target(S, groups, M):
    """S: rows (group_id, lo, hi, W, WY, W2V) for one target type. M: (R, G) pool count matrix; row 0 = point (all ones).
    Returns companions, theta (R, m) relative to median, and additivity pieces (R,) nonadd, total."""
    keep = components(S.lo.values, S.hi.values, set(S.lo) | set(S.hi))
    S = S[S.lo.isin(keep) & S.hi.isin(keep)]
    comps = sorted(keep)
    ci = {c: i for i, c in enumerate(comps)}
    m = len(comps)
    pairs = S[["lo", "hi"]].drop_duplicates().reset_index(drop=True)
    pi = {(a, b): i for i, (a, b) in enumerate(zip(pairs.lo, pairs.hi))}
    P = len(pairs)
    X = np.zeros((P, m))
    X[np.arange(P), pairs.lo.map(ci).values] = -1.0
    X[np.arange(P), pairs.hi.map(ci).values] = 1.0
    gi = {g: i for i, g in enumerate(groups)}
    G = len(groups)
    Wg, WYg, VVg = (np.zeros((G, P)) for _ in range(3))
    r = S.group_id.map(gi).values
    c = np.array([pi[(a, b)] for a, b in zip(S.lo, S.hi)])
    np.add.at(Wg, (r, c), S.W.values)
    np.add.at(WYg, (r, c), S.WY.values)
    np.add.at(VVg, (r, c), S.W2V.values)
    # pools per companion
    inv = np.zeros((G, m), bool)
    for a, b, g in zip(S.lo, S.hi, r):
        inv[g, ci[a]] = inv[g, ci[b]] = True
    n_pools = inv.sum(0)
    R = M.shape[0]
    theta = np.full((R, m), np.nan)
    nonadd = np.full(R, np.nan)
    total = np.full(R, np.nan)
    for s in range(0, R, 500):
        Mb = M[s:s + 500]
        W = Mb @ Wg
        WY = Mb @ WYg
        VV = (Mb ** 2) @ VVg
        ok = W > 0
        ybar = np.where(ok, WY / np.where(ok, W, 1), 0.0)
        var = np.where(ok, VV / np.where(ok, W, 1) ** 2, 0.0)
        A = np.einsum("bp,pi,pj->bij", W, X, X)
        bvec = np.einsum("bp,pi->bi", WY, X)
        Ap = np.linalg.pinv(A, hermitian=True)
        th = np.einsum("bij,bj->bi", Ap, bvec)
        present = (Mb @ inv.astype(float)) > 0
        th = np.where(present, th, np.nan)
        med = np.nanmedian(th, axis=1, keepdims=True)
        theta[s:s + len(Mb)] = th - med
        # additivity (pair means, weights normalised within the target)
        f = np.einsum("pi,bi->bp", X, np.nan_to_num(th))
        om = W / W.sum(1, keepdims=True)
        res2 = (om * (ybar - f) ** 2).sum(1)
        H = np.einsum("pi,bij,qj,bq->bpq", X, Ap, X, W)  # X (X'WX)^+ X' W
        IH = np.eye(P)[None] - H
        expn = np.einsum("bp,bpq,bq->b", om, IH ** 2, var)
        nonadd[s:s + len(Mb)] = res2 - expn
        total[s:s + len(Mb)] = (om * ybar ** 2).sum(1) - (om * var).sum(1)
    return comps, theta, n_pools, nonadd, total


def boot_matrix(groups):
    rng = np.random.default_rng(SEED)
    G = len(groups)
    M = np.zeros((B + 1, G))
    M[0] = 1.0
    idx = rng.integers(0, G, size=(B, G))
    for b in range(B):
        M[b + 1] = np.bincount(idx[b], minlength=G)
    return M


def summarise(theta, n_pools, comps, gen, target):
    pt, bt = theta[0], theta[1:]
    rows = []
    for j, c in enumerate(comps):
        v = bt[:, j]
        v = v[np.isfinite(v)]
        p = min(1.0, max(2 / (len(v) + 1), 2 * min((v <= 0).mean(), (v >= 0).mean())))
        rows.append(dict(generator=gen, target_type=target, companion_type=c, theta_vs_median_pp=100 * pt[j],
                         lo=100 * np.quantile(v, 0.025), hi=100 * np.quantile(v, 0.975), p_boot=p, n_pools=int(n_pools[j])))
    return rows


def prepare(gen, split):
    from mife.k10paper import kdata
    from mife.k10paper.ev.matches import load
    from encompassing import hier_weights
    c = load("companion_pairs")
    c = c[["group_id", "task_key", "ctx", "cmp_id", "k", "prompt_a", "prompt_b", "rule_id", "type_id", "comp_a_type", "comp_b_type"]]
    c["w"] = hier_weights(c, "k", ["task_key", "ctx", "cmp_id"])
    L = kdata.labels_prompt_rule(gen, split).set_index(["prompt_id", "rule_id"])[["v", "n"]]
    p = (L.v / L.n)
    var = p * (1 - p) / (L.n - 1)
    ka = pd.MultiIndex.from_arrays([c.prompt_a, c.rule_id])
    kb = pd.MultiIndex.from_arrays([c.prompt_b, c.rule_id])
    y = p.reindex(kb).values - p.reindex(ka).values
    V = var.reindex(kb).values + var.reindex(ka).values
    assert np.isfinite(y).all()
    flip = (c.comp_a_type > c.comp_b_type).values
    D = pd.DataFrame({"type_id": c.type_id.values, "group_id": c.group_id.values,
                      "lo": np.where(flip, c.comp_b_type, c.comp_a_type), "hi": np.where(flip, c.comp_a_type, c.comp_b_type),
                      "w": c.w.values, "y": np.where(flip, -y, y), "V": V})
    D = D[D.lo != D.hi]
    D["WY"] = D.w * D.y
    D["W2V"] = D.w ** 2 * D.V
    S = D.groupby(["type_id", "group_id", "lo", "hi"], sort=False).agg(W=("w", "sum"), WY=("WY", "sum"), W2V=("W2V", "sum")).reset_index()
    return S


def run_gen(S, gen):
    groups = sorted(S.group_id.unique())
    M = boot_matrix(groups)
    rows, NA, TT = [], [], []
    for t, St in S.groupby("type_id"):
        comps, theta, npools, nonadd, total = fit_target(St, groups, M)
        rows += summarise(theta, npools, comps, gen, t)
        NA.append(nonadd)
        TT.append(total)
    NA, TT = np.vstack(NA).mean(0), np.vstack(TT).mean(0)
    share = 1 - NA / TT
    def iv(a, f=lambda x: x):
        b = a[1:][np.isfinite(a[1:])]
        return f(a[0]), f(np.quantile(b, 0.025)), f(np.quantile(b, 0.975))
    rms = lambda x: 100 * np.sqrt(max(x, 0.0))
    add = [dict(generator=gen, quantity=q, est=e, lo=l, hi=h) for q, (e, l, h) in
           (("nonadditive_rms_pp", iv(NA, rms)), ("pair_mean_rms_pp", iv(TT, rms)), ("share_additive", iv(share)))]
    T = pd.DataFrame(rows)
    T["eligible"] = T.n_pools >= 6
    T["q_bh"] = np.nan
    T.loc[T.eligible, "q_bh"] = bh(T.loc[T.eligible, "p_boot"].values)
    return T, add


def compare(T, split):
    old = pd.read_csv(HERE / "tables_full" / f"companion_pairs_{split}.csv")
    m = T.merge(old[["generator", "target_type", "companion_type", "effect_pp", "q_bh", "n_pools"]].rename(
        columns={"effect_pp": "old_effect_pp", "q_bh": "old_q", "n_pools": "old_n_pools"}), on=["generator", "target_type", "companion_type"], how="outer")
    out = []
    for g, x in m.groupby("generator"):
        e = x.dropna(subset=["theta_vs_median_pp", "old_effect_pp"])
        sig_new = e.q_bh < 0.05
        sig_old = e.old_q < 0.05
        out.append(dict(generator=g, n_cells=len(e), corr=np.corrcoef(e.theta_vs_median_pp, e.old_effect_pp)[0, 1],
                        sig_old=int(sig_old.sum()), sig_new=int(sig_new.sum()), sig_both_same_sign=int((sig_old & sig_new & (np.sign(e.theta_vs_median_pp) == np.sign(e.old_effect_pp))).sum()),
                        old_only=int((sig_old & ~sig_new).sum()), new_only=int((sig_new & ~sig_old).sum()),
                        old_negative_sig=int((sig_old & (e.old_effect_pp < 0)).sum()),
                        old_negative_sig_still_negative_sig=int((sig_old & (e.old_effect_pp < 0) & sig_new & (e.theta_vs_median_pp < 0)).sum())))
    return pd.DataFrame(out), m


def selftest():
    rng = np.random.default_rng(1)
    comps = list("ABCDEFG")
    true = dict(zip(comps, [0.0, 0.05, -0.02, 0.30, 0.01, -0.04, 0.02]))
    groups = [f"g{i:02d}" for i in range(22)]
    rows = []
    for g in groups:
        for _ in range(400):
            a, b = rng.choice(comps, 2, replace=False)
            lo, hi = sorted([a, b])
            y = true[hi] - true[lo] + rng.normal(0, 0.05)
            rows.append(("t", g, lo, hi, 1.0, y, 0.05 ** 2))
    S = pd.DataFrame(rows, columns=["type_id", "group_id", "lo", "hi", "W", "WY", "W2V"])
    S = S.groupby(["type_id", "group_id", "lo", "hi"]).sum().reset_index()
    M = boot_matrix(groups)[:501]
    cs, th, npools, na, tt = fit_target(S, groups, M)
    med = np.median(list(true.values()))
    est = dict(zip(cs, th[0]))
    err = max(abs(est[c] - (true[c] - med)) for c in comps)
    print("selftest max |theta error|:", round(err, 4), "share additive:", round(1 - na[0] / tt[0], 3),
          "nonadd ms:", f"{na[0]:.2e}")
    assert err < 0.01 and abs(1 - na[0] / tt[0] - 1) < 0.05
    print("selftest ok")


def main():
    if "--selftest" in sys.argv:
        selftest()
        return
    sys.path.insert(0, str(HERE))
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    Ts, adds = [], []
    for gen in GENS:
        S = prepare(gen, SPLIT)
        gc.collect()
        T, add = run_gen(S, gen)
        Ts.append(T)
        adds += add
        print(gen, "done;", int((T.q_bh < 0.05).sum()), "of", int(T.eligible.sum()), "eligible cells q<0.05;",
              {a["quantity"]: round(a["est"], 3) for a in add}, flush=True)
    T = pd.concat(Ts)
    T["split"] = SPLIT
    T.to_csv(OUT / f"companion_additive_theta_{SPLIT}.csv", index=False)
    A = pd.DataFrame(adds)
    A.to_csv(OUT / f"companion_additive_additivity_{SPLIT}.csv", index=False)
    C, m = compare(T, SPLIT)
    C.to_csv(OUT / f"companion_additive_compare_{SPLIT}.csv", index=False)
    m.to_csv(OUT / f"companion_additive_vs_old_{SPLIT}.csv", index=False)
    with pd.option_context("display.width", 220):
        print(A.round(3).to_string(index=False))
        print(C.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
