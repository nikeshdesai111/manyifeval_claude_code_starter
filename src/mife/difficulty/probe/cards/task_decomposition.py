"""Task effect, task x rule interaction (difference in differences), and where/why probes win (exploratory;
spec: PRESPEC_task_decomposition.md).

A1 per-type response-level permutation test (3 tasks per pool x configuration x rule); A2 noise-corrected task x rule
interaction from double-centred 3 x k tables (probability scale, logit scale, away from floor/ceiling) plus task RMS
for scale; B probe on task swaps for high vs low task-sensitivity types (median split on TRAIN); C probe beyond type /
family / risk and on the interaction residuals. Runs on the Mac, TRAIN first:

  cd ~/Documents/manyifeval_difficulty   (difficulty build; TEST only after its prespec)
  for s in train test; do MIFE_DPROBE_SPLIT=$s MIFE_DPROBE_GENS=llama,gemma2b,gemma9b PYTHONPATH=src \
      .venv/bin/python -m mife.difficulty.probe.cards.task_decomposition; done

Writes results/difficulty/probe/cards/task_{perm,interaction,probe}_{split}.csv (+ task_sensitivity_split_train.csv).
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


def exact_logit_var(v, n):
    """Variance of the empirical logit log((X+0.5)/(n-X+0.5)) with X ~ Bin(n, p~), p~ = (v+0.5)/(n+1), computed exactly."""
    from scipy.stats import binom
    v = np.asarray(v, float)
    n = np.asarray(n, int)
    out = np.empty(len(v))
    pt = (v + 0.5) / (n + 1)
    for nn in np.unique(n):
        idx = np.where(n == nn)[0]
        xs = np.arange(nn + 1)
        f = np.log((xs + 0.5) / (nn - xs + 0.5))
        w = binom.pmf(xs[None, :], nn, pt[idx, None])
        m1 = (w * f).sum(1)
        out[idx] = (w * f ** 2).sum(1) - m1 ** 2
    return out


def cells_from_pairs(t):
    """One row per (pool, config, task, rule) cell from task_pairs."""
    base = ["group_id", "config_id", "k", "slot", "rule_id", "type_id"]
    a = t[base + ["prompt_a", "task_a", "family_a"]].rename(columns={"prompt_a": "prompt_id", "task_a": "task_key", "family_a": "family"})
    b = t[base + ["prompt_b", "task_b", "family_b"]].rename(columns={"prompt_b": "prompt_id", "task_b": "task_key", "family_b": "family"})
    return pd.concat([a, b]).drop_duplicates(["group_id", "config_id", "task_key", "rule_id"]).reset_index(drop=True)


# ------------------------------------------------------------------ A1: response-level permutation per type
def perm_type(h, n_perm=1000, seed=20261129):
    """h: one row per (context, task prompt) for one type; context = (group, config, rule); columns ctx, v, n."""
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
    start = np.r_[0, np.cumsum(m)[:-1]]
    pos = np.arange(len(h)) - start[ci]
    good_tot = np.bincount(ci, weights=v, minlength=nctx).astype(np.int64)
    n_tot = np.bincount(ci, weights=n, minlength=nctx).astype(np.int64)
    order = [np.where(pos == j)[0] for j in range(m.max())]
    null = np.empty(n_perm)
    for b in range(n_perm):
        good, left = good_tot.copy(), n_tot.copy()
        vv = np.empty_like(v)
        for rows in order:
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
    return dict(stat_obs=obs, null_mean=null.mean(), excess=obs - null.mean(), p_perm=(1 + (null >= obs).sum()) / (n_perm + 1),
                n_contexts=int(nctx))


# ------------------------------------------------------------------ A2: interaction (double-centred residuals)
def double_center(C, val):
    g = C.groupby(["group_id", "config_id"])
    tm = C.groupby(["group_id", "config_id", "task_key"])[val].transform("mean")
    rm = C.groupby(["group_id", "config_id", "rule_id"])[val].transform("mean")
    gm = g[val].transform("mean")
    return C[val] - tm - rm + gm


def interaction_var(C, val, var):
    """Per configuration noise-corrected interaction variance and task variance (needs a full 3 x k table)."""
    D = C.copy()
    D["r"] = double_center(D, val)
    I = D.groupby(["group_id", "config_id"]).task_key.transform("nunique")
    J = D.groupby(["group_id", "config_id"]).rule_id.transform("nunique")
    D["r2"] = D.r ** 2
    D["cs"] = (1 - 1 / I) * (1 - 1 / J) * D[var]
    agg = D.groupby(["group_id", "config_id"]).agg(k=("k", "first"), I=("task_key", "nunique"), J=("rule_id", "nunique"),
                                                    rss=("r2", "sum"), cs=("cs", "sum")).reset_index()
    agg = agg[(agg.I == 3) & (agg.J >= 2)]
    agg["ivar"] = (agg.rss - agg.cs) / ((agg.I - 1) * (agg.J - 1))
    # task variance of a rule across its 3 tasks, noise-corrected, averaged over the configuration's rules
    D["dev2"] = (D[val] - D.groupby(["group_id", "config_id", "rule_id"])[val].transform("mean")) ** 2
    tv = D.groupby(["group_id", "config_id", "rule_id"]).agg(ss=("dev2", "sum"), vs=(var, "sum"), m=("task_key", "size")).reset_index()
    tv = tv[tv.m == 3]
    tv["tvar"] = (tv.ss - (1 - 1 / 3) * tv.vs) / 2
    agg = agg.merge(tv.groupby(["group_id", "config_id"]).tvar.mean().reset_index(), on=["group_id", "config_id"])
    return agg


def rms_estimate(agg, col, boot, mult=100.0):
    tabs = group_table(agg.assign(cfg=agg.config_id), [col], ["k"], ["cfg"])
    r = estimate(tabs, boot, lambda m: m[col], with_loo=False)
    f = lambda x: mult * np.sqrt(max(x, 0.0))
    return dict(rms_pp=f(r["est"]), lo=f(r["lo"]), hi=f(r["hi"]), var_est=r["est"], var_lo=r["lo"], var_hi=r["hi"])


# ------------------------------------------------------------------ B/C probe scoring
def demean(A, keys):
    g = A.groupby(keys)[DCOLS].transform("mean")
    Q = A.copy()
    Q[DCOLS] = A[DCOLS].values - g.values
    return Q


def score(D, part, subset, version, boot, gen, split, levels, with_corr):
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
    tabs = group_table(D, cols, ["k"], levels)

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


def analyse(gen, split, t, lab, x, strong_split=None, do_a=True):
    """t: task_pairs; lab: (prompt_id, rule_id) -> v, n; x: eval2 rates frame (p_obs and predictions) or None."""
    C = cells_from_pairs(t)
    key = pd.MultiIndex.from_arrays([C.prompt_id, C.rule_id])
    C["v"] = lab.v.reindex(key).values
    C["n"] = lab.n.reindex(key).values
    C = C[C.n.notna() & (C.n > 1)].copy()
    C["p"] = C.v / C.n
    C["var_p"] = C.p * (1 - C.p) / (C.n - 1)
    pt = (C.v + 0.5) / (C.n + 1)
    C["lg"] = np.log(pt / (1 - pt))
    C["var_lg"] = exact_logit_var(C.v.values, C.n.values)  # binomial-exact variance of the empirical logit at p~
    boot = Boot(sorted(C.group_id.unique()))
    perm, inter, probe = [], [], []
    # A1
    C["ctx"] = C.group_id.astype(str) + "|" + C.config_id.astype(str) + "|" + C.rule_id.astype(str)
    for ty, h in (C.groupby("type_id") if do_a else []):
        full = h.groupby("ctx").task_key.transform("size") == 3
        perm.append({"split": split, "generator": gen, "type_id": ty, **perm_type(h[full])})
    # A2
    mean3 = C.groupby(["group_id", "config_id", "rule_id"]).p.transform("mean")
    for scale, val, var, sub in ((("probability", "p", "var_p", None), ("logit", "lg", "var_lg", None),
                                  ("probability_10to90", "p", "var_p", (mean3 >= 0.10) & (mean3 <= 0.90))) if do_a else ()):
        D = C if sub is None else C[sub.values]
        agg = interaction_var(D, val, var)
        mult = 1.0 if scale == "logit" else 100.0  # logit scale reported in logit units
        ri, rt = rms_estimate(agg, "ivar", boot, mult), rms_estimate(agg, "tvar", boot, mult)
        inter.append(dict(split=split, generator=gen, scale=scale, interaction_rms=ri["rms_pp"], interaction_lo=ri["lo"],
                          interaction_hi=ri["hi"], interaction_var_lo=ri["var_lo"], task_rms=rt["rms_pp"], task_lo=rt["lo"],
                          task_hi=rt["hi"], n_configs=len(agg), n_pools=agg.group_id.nunique()))
    if x is not None:
        # B: task swaps, high vs low task-sensitivity types
        T = t.reset_index(drop=True).copy()
        ka = pd.MultiIndex.from_arrays([T.prompt_a, T.rule_id])
        kb = pd.MultiIndex.from_arrays([T.prompt_b, T.rule_id])
        pa, pb = x.p_obs.reindex(ka).values, x.p_obs.reindex(kb).values
        T["dobs"] = pb - pa
        for p in PREDS:
            T[f"d_{p}"] = x[p].reindex(kb).values - x[p].reindex(ka).values
        T["base"] = (pa + pb) / 2
        T = T[T.dobs.notna()].copy()
        T["risk_decile"] = pd.qcut(T.base, 10, labels=False, duplicates="drop").values
        T["cell"] = T.cmp_id
        lv = ["config_id", "cell"]
        high = T.type_id.isin(set(strong_split.loc[strong_split.group == "high", "type_id"])).values
        for sub, mask in (("all", np.ones(len(T), bool)), ("high_task_sensitivity", high), ("low_task_sensitivity", ~high)):
            probe += score(T[mask], "where", sub, "raw", boot, gen, split, lv, with_corr=False)
        for version, keys in (("type", ["type_id", "k", "slot"]),
                              ("type_family_risk", ["type_id", "k", "slot", "family_a", "family_b", "risk_decile"])):
            probe += score(demean(T, keys), "beyond", "all", version, boot, gen, split, lv, with_corr=True)
            gc.collect()
        del T
        gc.collect()
        # C: interaction residuals, observed vs predicted
        R = C[["group_id", "config_id", "task_key", "rule_id", "k", "prompt_id"]].copy()
        key = pd.MultiIndex.from_arrays([R.prompt_id, R.rule_id])
        R["po"] = x.p_obs.reindex(key).values
        for p in PREDS:
            R[f"q_{p}"] = x[p].reindex(key).values
        R = R.dropna()
        full = (R.groupby(["group_id", "config_id"]).task_key.transform("nunique") == 3)
        R = R[full].copy()
        R["dobs"] = double_center(R, "po")
        for p in PREDS:
            R[f"d_{p}"] = double_center(R, f"q_{p}")
        R["cell"] = R.task_key.astype(str) + "|" + R.rule_id.astype(str)
        probe += score(R, "interaction", "all", "residual", boot, gen, split, ["config_id", "cell"], with_corr=True)
    return perm, inter, probe


def run():
    from mife.difficulty.probe import kdata
    from mife.difficulty.probe.ev.common import GENS, data
    from mife.difficulty.probe.ev.paths import SPLIT
    OUT.mkdir(parents=True, exist_ok=True)
    split_path = OUT / "task_sensitivity_split_train.csv"
    if SPLIT == "test":
        assert split_path.exists(), "run the TRAIN split first (it writes the high/low task-sensitivity split)"
        SS = pd.read_csv(split_path)
    perm, inter, probe, splits = [], [], [], []
    t = matches.load("task_pairs")
    for gen in GENS:
        L = kdata.labels_prompt_rule(gen, SPLIT)
        lab = L.set_index(["prompt_id", "rule_id"])[["v", "n"]]
        # A first (no predictions needed) to define the TRAIN split before probe scoring
        pm, it, _ = analyse(gen, SPLIT, t, lab, None)
        perm += pm
        inter += it
        if SPLIT == "train":
            P = pd.DataFrame(pm)
            med = P.excess.median()
            S = P[["type_id", "excess"]].assign(generator=gen, group=np.where(P.excess > med, "high", "low"))
            splits.append(S)
        else:
            S = SS[SS.generator == gen]
        print(gen, "part A done", flush=True)
        d = data(gen)
        x, _ = eval2._rates(d)
        del d
        gc.collect()
        _, _, pr = analyse(gen, SPLIT, t, lab, x, strong_split=S, do_a=False)
        probe += pr
        del x, L, lab
        gc.collect()
        print(gen, "done", flush=True)
    PM, IN, PR = pd.DataFrame(perm), pd.DataFrame(inter), pd.DataFrame(probe)
    PM["q_bh"] = bh(PM.p_perm.values)
    PM.to_csv(OUT / f"task_perm_{SPLIT}.csv", index=False)
    IN.to_csv(OUT / f"task_interaction_{SPLIT}.csv", index=False)
    PR.to_csv(OUT / f"task_probe_{SPLIT}.csv", index=False)
    if SPLIT == "train":
        pd.concat(splits).to_csv(split_path, index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 1000):
        print("A1 PERMUTATION (per type)")
        print(PM[["split", "generator", "type_id", "excess", "p_perm", "q_bh"]].round(5).to_string(index=False))
        print("A1 task-sensitive types (q<0.05):", PM[PM.q_bh < 0.05].groupby("generator").size().to_dict())
        print("A2 INTERACTION (noise-corrected RMS: pts on probability scales, logit units on the logit scale)")
        print(IN.round(3).to_string(index=False))
        print("PROBE (#2-#4)")
        show = PR[PR.comparison.isin(["#2", "#3", "#4"]) & PR.metric.isin(["pct_error_reduction", "corr_candidate", "corr_comparator", "corr_diff"])]
        print(show[["split", "generator", "part", "subset", "version", "comparison", "metric", "est", "lo", "hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
