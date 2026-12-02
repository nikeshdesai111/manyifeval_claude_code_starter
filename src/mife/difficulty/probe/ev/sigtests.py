"""Formal tests (owner request 2026-11-29), K10 TEST observed outcomes, each generator:
1. Position contrasts pooled over k (equal weight per k): ends - middle (k>=3), last - all others (k>=2), last - second-to-last
   (k>=2). Estimate, 22-pool bootstrap 95% interval (10,000 draws) and a pool-level sign-flip permutation test: each pool's
   k-averaged contrast is one value; under the null of no effect its sign is exchangeable (100,000 random flips).
   Holm correction across all contrasts x generators.
2. Append curve shape: per transition k -> k+1 the retained-rule change (as in the append card); early slope = OLS slope of
   the effect over transitions 1->2 .. 4->5, late slope = over 4->5 .. 8->9 (only the transitions present in the split;
   difficulty TRAIN, like K10 TRAIN, has no 5->6 or 6->7), and their difference; all from the same
   bootstrap replicates (whole pools resampled), with percentile intervals and bootstrap p-values.
Writes tables/sig_position_pooled.csv and tables/sig_append_shape.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import kdata
from .common import GENS
from .matches import load
from .paths import EVAL_DIR, SPLIT
from .position2 import cells, contrasts
from .stats import Boot, group_table

T = EVAL_DIR / "tables"


def pool_matrix(df, val, strata, levels, groups):
    tab = group_table(df, [val], strata, levels)[val].reindex(columns=groups)
    return tab  # rows = strata, cols = pools


def boot_macro(tab, boot):
    X = tab.to_numpy(float)
    S = ~np.isnan(X)
    out = []
    for W in (boot.one, boot.M):
        num = W @ np.nan_to_num(X).T
        den = W @ S.T.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.nanmean(np.where(den > 0, num / den, np.nan), axis=1))
    return out[0][0], out[1]


def signflip(v, n=100_000, seed=20261129):
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    obs = v.mean()
    s = rng.choice([-1.0, 1.0], size=(n, len(v)))
    null = (s * np.abs(v)).mean(1) if False else (s * v).mean(1)
    return (1 + (np.abs(null) >= abs(obs)).sum()) / (n + 1)


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate(np.minimum(1, p[o] * (m - np.arange(m))))
    out = np.empty(m)
    out[o] = adj
    return out


def position():
    rows = []
    for gen in GENS:
        c = cells(gen)
        groups = sorted(c.group_id.unique())
        boot = Boot(groups)
        _, C, C2 = contrasts(c)
        for name, D in (("ends_mid", C), ("last_others", C2), ("last_prev", C2)):
            tab = pool_matrix(D, name, ["k"], ["task_key", "ctx"], groups)
            est, b = boot_macro(tab, boot)
            pool_vals = np.nanmean(tab.to_numpy(float), axis=0)  # each pool: mean over the k it supports
            rows.append({"generator": gen, "contrast": name, "pp": 100 * est, "lo": 100 * np.nanquantile(b, 0.025),
                         "hi": 100 * np.nanquantile(b, 0.975), "p_signflip": signflip(pool_vals),
                         "pools_positive": int((pool_vals > 0).sum()), "pools": int(np.isfinite(pool_vals).sum())})
    R = pd.DataFrame(rows)
    R["p_holm"] = holm(R.p_signflip.values)
    R.to_csv(T / "sig_position_pooled.csv", index=False)
    return R


def append_shape():
    a = load("append")
    rows = []
    trs = [f"{k}->{k + 1}" for k in range(1, 9)]
    for gen in GENS:
        L = kdata.labels_prompt_rule(gen, SPLIT)
        x = (L.v / L.n).values
        idx = pd.Series(x, index=pd.MultiIndex.from_arrays([L.prompt_id, L.rule_id]))
        d = a.copy()
        d["dobs"] = idx.reindex(pd.MultiIndex.from_arrays([d.prompt_after, d.rule_id])).values - \
            idx.reindex(pd.MultiIndex.from_arrays([d.prompt_before, d.rule_id])).values
        groups = sorted(d.group_id.unique())
        boot = Boot(groups)
        tab = pool_matrix(d, "dobs", ["transition"], ["task_key", "pair_id"], groups).reindex(trs)
        X = tab.to_numpy(float)
        S = ~np.isnan(X)
        means = {}
        for kind, W in (("pt", boot.one), ("bt", boot.M)):
            with np.errstate(invalid="ignore", divide="ignore"):
                means[kind] = 100 * (W @ np.nan_to_num(X).T) / (W @ S.T.astype(float))  # (b, 8)
        xs = np.arange(1, 9, dtype=float)

        have = S.any(1)  # transitions present in this split (difficulty / K10 TRAIN: no 5->6, 6->7)

        def slope(M, lo, hi):
            sel = (xs >= lo) & (xs <= hi) & have
            xx = xs[sel] - xs[sel].mean()
            return (M[:, sel] * xx).sum(1) / (xx ** 2).sum()
        for name, f in (("early_slope_1to5", lambda M: slope(M, 1, 4)), ("late_slope_4to9", lambda M: slope(M, 4, 8)),
                        ("early_minus_late", lambda M: slope(M, 1, 4) - slope(M, 4, 8))):
            pt, bt = f(means["pt"])[0], f(means["bt"])
            bt = bt[np.isfinite(bt)]
            p = 2 * min((bt <= 0).mean(), (bt >= 0).mean())
            rows.append({"generator": gen, "quantity": name, "pp_per_step": pt, "lo": np.quantile(bt, 0.025),
                         "hi": np.quantile(bt, 0.975), "p_boot": max(p, 1 / len(bt)),
                         "transitions_used": ",".join(t for t, h in zip(trs, have) if h)})
    R = pd.DataFrame(rows)
    R.to_csv(T / "sig_append_shape.csv", index=False)
    return R


if __name__ == "__main__":
    print(position().round(4).to_string())
    print(append_shape().round(3).to_string())
