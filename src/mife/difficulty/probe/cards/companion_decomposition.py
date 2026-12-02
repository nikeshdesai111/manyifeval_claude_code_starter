"""Companion effect: strict tests and where/why probes win (exploratory; spec: PRESPEC_companion_decomposition.md).

A1 per-type response-level permutation test (C1 contexts); A2 exact pool sign-flip p per target x companion pair;
B probe Delta-MSE / % error on swaps involving TRAIN-defined strong vs weak pairs; C correlation gain after demeaning
within (type, k, slots) / + companion types / + risk decile. Runs on the Mac, TRAIN first (writes the strong-pair list
that TEST reads):

  cd ~/Documents/manyifeval_difficulty   (difficulty build; TEST only after its prespec)
  for s in train test; do MIFE_DPROBE_SPLIT=$s MIFE_DPROBE_GENS=llama,gemma2b,gemma9b PYTHONPATH=src \
      .venv/bin/python -m mife.difficulty.probe.cards.companion_decomposition; done

Writes results/difficulty/probe/cards/companion_{perm,pairs,probe}_{split}.csv (+ companion_strong_pairs_train.csv) and prints a
summary.
"""
from __future__ import annotations

import gc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from mife.difficulty.probe.ev import eval2, matches
from mife.difficulty.probe.ev.common import COMPS, PREDS
from mife.difficulty.probe.ev.stats import Boot, estimate, group_table

from mife.difficulty.probe.ev.paths import EVAL_DIR as _EV  # noqa: E402
OUT = _EV / "cards"
warnings.filterwarnings("ignore", category=RuntimeWarning)
DCOLS = ["dobs"] + [f"d_{p}" for p in PREDS]


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def signflip(v, n=100_000, seed=20261129):
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    obs = v.mean()
    null = (rng.choice([-1.0, 1.0], size=(n, len(v))) * v).mean(1)
    return (1 + (np.abs(null) >= abs(obs)).sum()) / (n + 1)


# ------------------------------------------------------------------ A1: response-level permutation test per type
def perm_type(h: pd.DataFrame, n_perm=1000, seed=20261129):
    """h: one row per (ctx, companion prompt) for one target type, with v (violations) and n (responses)."""
    rng = np.random.default_rng(seed)
    h = h.sort_values("ctx")
    ci = pd.factorize(h.ctx)[0]
    nctx = ci.max() + 1
    v = h.v.values.astype(np.int64)
    n = h.n.values.astype(np.int64)
    m = np.bincount(ci, minlength=nctx)

    def stat(vv):
        r = vv / n
        mu = np.bincount(ci, weights=r, minlength=nctx) / m
        return (np.bincount(ci, weights=(r - mu[ci]) ** 2, minlength=nctx) / m).mean()
    obs = stat(v)
    # within-context position of each row (0..m-1) for sequential hypergeometric allocation
    start = np.r_[0, np.cumsum(m)[:-1]]
    pos = np.arange(len(h)) - start[ci]
    good_tot = np.bincount(ci, weights=v, minlength=nctx).astype(np.int64)
    n_tot = np.bincount(ci, weights=n, minlength=nctx).astype(np.int64)
    order = [np.where(pos == j)[0] for j in range(m.max())]
    null = np.empty(n_perm)
    for b in range(n_perm):
        good = good_tot.copy()
        left = n_tot.copy()
        vv = np.empty_like(v)
        for j, rows in enumerate(order):
            c = ci[rows]
            last = pos[rows] == m[c] - 1
            draw = np.where(last, good[c], 0)
            nl = ~last
            if nl.any():
                cc = c[nl]
                draw[nl] = rng.hypergeometric(good[cc], left[cc] - good[cc], n[rows][nl])
            vv[rows] = draw
            good[c] -= draw
            left[c] -= n[rows]
        null[b] = stat(vv)
    return dict(stat_obs=obs, null_mean=null.mean(), null_q95=np.quantile(null, 0.95),
                p_perm=(1 + (null >= obs).sum()) / (n_perm + 1), n_contexts=int(nctx), n_rows=int(len(h)))


def load_ctx(gen, split, lab):
    h = matches.load("companion_ctx")
    k = pd.MultiIndex.from_arrays([h.prompt_id, h.rule_id])
    h["v"] = lab.v.reindex(k).values
    h["n"] = lab.n.reindex(k).values
    h = h[h.n.notna()]
    m = h.groupby("ctx").prompt_id.transform("size")
    return h[m >= 2].copy()


# ------------------------------------------------------------------ A2: pair effects with exact sign-flip p
def pair_table(h, boot, gen, split):
    h = h.copy()
    h["p"] = h.v / h.n
    s_ = h.groupby("ctx").p.transform("sum")
    n_ = h.groupby("ctx").p.transform("size")
    h["dsig"] = h.p - (s_ - h.p) / (n_ - 1)
    tabs = group_table(h, ["dsig"], ["type_id", "comp_type_id"], ["task_key", "ctx"])
    T = tabs["dsig"].reindex(columns=boot.groups)
    X = T.to_numpy(float)
    S = ~np.isnan(X)
    with np.errstate(invalid="ignore", divide="ignore"):
        bt = 100 * (boot.M @ np.nan_to_num(X).T) / (boot.M @ S.T.astype(float))
    rows = []
    for i, (tt, ct) in enumerate(T.index):
        v = X[i]
        rows.append(dict(split=split, generator=gen, target_type=tt, companion_type=ct, effect_pp=100 * np.nanmean(v),
                         lo=np.nanquantile(bt[:, i], 0.025), hi=np.nanquantile(bt[:, i], 0.975),
                         n_pools=int(np.isfinite(v).sum()), p_signflip=signflip(v)))
    R = pd.DataFrame(rows)
    R["eligible"] = R.n_pools >= 5
    R["q_bh"] = np.nan
    R.loc[R.eligible, "q_bh"] = bh(R.loc[R.eligible, "p_signflip"].values)
    return R


# ------------------------------------------------------------------ B/C: probe scoring on C2 swaps
def swaps(d):
    x, _ = eval2._rates(d)
    c = matches.load("companion_pairs")
    ka = pd.MultiIndex.from_arrays([c.prompt_a, c.rule_id])
    kb = pd.MultiIndex.from_arrays([c.prompt_b, c.rule_id])
    pa, pb = x.p_obs.reindex(ka).values, x.p_obs.reindex(kb).values
    c["dobs"] = pb - pa
    for p in PREDS:
        c[f"d_{p}"] = x[p].reindex(kb).values - x[p].reindex(ka).values
    assert c.dobs.notna().all()
    flip = (c.comp_a_type > c.comp_b_type).values  # orient so that the companion-type pair is in sorted order
    c.loc[flip, DCOLS] = -c.loc[flip, DCOLS].values
    c["ct_lo"] = np.where(flip, c.comp_b_type, c.comp_a_type)
    c["ct_hi"] = np.where(flip, c.comp_a_type, c.comp_b_type)
    c["risk_decile"] = pd.qcut(pd.Series((pa + pb) / 2), 10, labels=False, duplicates="drop").values
    keep = ["cmp_id", "ctx", "group_id", "task_key", "k", "target_slot", "replacement_slot", "type_id", "ct_lo", "ct_hi",
            "risk_decile"] + DCOLS
    return c[keep]


def demean(A, keys):
    g = A.groupby(keys)[DCOLS].transform("mean")
    Q = A.copy()
    Q[DCOLS] = A[DCOLS].values - g.values
    return Q


def score(D, part, subset, version, boot, gen, split, with_corr):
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
    tabs = group_table(D, cols, ["k"], ["task_key", "ctx", "cmp_id"])

    def corr(m, p):
        cov = m[f"op_{p}"] - m[f"d_{p}"] * m["dobs"]
        return cov / np.sqrt((m[f"pp_{p}"] - m[f"d_{p}"] ** 2) * (m["oo"] - m["dobs"] ** 2))
    rows = []
    for cid, comp, cand, _, prim in COMPS:
        base = dict(split=split, generator=gen, part=part, subset=subset, version=version, comparison=cid,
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
    from mife.difficulty.probe import kdata
    from mife.difficulty.probe.ev.common import GENS, data
    from mife.difficulty.probe.ev.paths import SPLIT
    OUT.mkdir(parents=True, exist_ok=True)
    perm, pairs, probe = [], [], []
    strong_path = OUT / "companion_strong_pairs_train.csv"
    if SPLIT == "test":
        assert strong_path.exists(), "run the TRAIN split first (it writes the strong-pair list)"
        STRONG = pd.read_csv(strong_path)
    for gen in GENS:
        L = kdata.labels_prompt_rule(gen, SPLIT)
        lab = L.set_index(["prompt_id", "rule_id"])[["v", "n"]]
        h = load_ctx(gen, SPLIT, lab)
        groups = sorted(h.group_id.unique())
        boot = Boot(groups)
        for t, ht in h.groupby("type_id"):
            perm.append({"split": SPLIT, "generator": gen, "type_id": t, **perm_type(ht)})
        P = pair_table(h, boot, gen, SPLIT)
        pairs.append(P)
        del h, L, lab
        gc.collect()
        print(gen, "part A done", flush=True)
        if SPLIT == "train":
            strong = P[(P.q_bh < 0.05)][["generator", "target_type", "companion_type"]]
        else:
            strong = STRONG[STRONG.generator == gen]
        sset = set(zip(strong.target_type, strong.companion_type))
        d = data(gen)
        boot = Boot(sorted(d.group_id.unique()))
        c = swaps(d)
        del d
        gc.collect()
        is_strong = np.array([(t, a) in sset or (t, b) in sset for t, a, b in zip(c.type_id, c.ct_lo, c.ct_hi)])
        for sub, mask in (("all", np.ones(len(c), bool)), ("strong", is_strong), ("weak", ~is_strong)):
            probe += score(c[mask], "where", sub, "raw", boot, gen, SPLIT, with_corr=False)
        for version, keys in (("type", ["type_id", "k", "target_slot", "replacement_slot"]),
                              ("type_swap", ["type_id", "k", "target_slot", "replacement_slot", "ct_lo", "ct_hi"]),
                              ("type_swap_risk", ["type_id", "k", "target_slot", "replacement_slot", "ct_lo", "ct_hi", "risk_decile"])):
            probe += score(demean(c, keys), "beyond", "all", version, boot, gen, SPLIT, with_corr=True)
            gc.collect()
        print(gen, f"done; strong share of swaps: {is_strong.mean():.3f}; risk bins: {c.risk_decile.nunique()}", flush=True)
        del c
        gc.collect()
    PM, PA, PR = pd.DataFrame(perm), pd.concat(pairs), pd.DataFrame(probe)
    PM["q_bh"] = bh(PM.p_perm.values)
    PM.to_csv(OUT / f"companion_perm_{SPLIT}.csv", index=False)
    PA.to_csv(OUT / f"companion_pairs_{SPLIT}.csv", index=False)
    PR.to_csv(OUT / f"companion_probe_{SPLIT}.csv", index=False)
    if SPLIT == "train":
        PA[PA.q_bh < 0.05][["generator", "target_type", "companion_type", "effect_pp", "q_bh"]].to_csv(strong_path, index=False)
    # agreement across models (same sign, q < 0.05 in all three)
    w = PA.pivot_table(index=["target_type", "companion_type"], columns="generator", values=["effect_pp", "q_bh"])
    agree = []
    for (tt, ct), r in w.iterrows():
        qs = [r.get(("q_bh", g), np.nan) for g in GENS]
        es = [r.get(("effect_pp", g), np.nan) for g in GENS]
        if all(pd.notna(q) and q < 0.05 for q in qs) and (all(e > 0 for e in es) or all(e < 0 for e in es)):
            agree.append(dict(target_type=tt, companion_type=ct, **{f"{g}_pp": e for g, e in zip(GENS, es)}))
    AG = pd.DataFrame(agree)
    AG.to_csv(OUT / f"companion_pairs_agree_{SPLIT}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 1000):
        print("A1 PERMUTATION (per type)")
        print(PM[["split", "generator", "type_id", "p_perm", "q_bh", "n_contexts"]].round(4).to_string(index=False))
        print("A1 sensitive types (q<0.05):", PM[PM.q_bh < 0.05].groupby("generator").size().to_dict())
        print("A2 significant pairs per model:", PA[PA.q_bh < 0.05].groupby("generator").size().to_dict(),
              "eligible:", PA[PA.eligible].groupby("generator").size().to_dict())
        print("A2 AGREE IN ALL THREE (same sign, q<0.05):", len(AG))
        if len(AG):
            print(AG.round(1).to_string(index=False))
        print("PROBE (#2-#4)")
        show = PR[PR.comparison.isin(["#2", "#3", "#4"]) & PR.metric.isin(["pct_error_reduction", "corr_candidate", "corr_comparator", "corr_diff"])]
        print(show[["split", "generator", "part", "subset", "version", "comparison", "metric", "est", "lo", "hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
