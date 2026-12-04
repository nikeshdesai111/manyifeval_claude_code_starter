"""New claims N1-N3 (spec PRESPEC_new_claims_N1_N4.md, sha256 dae76728…). N4 needs no computation.
Run: MIFE_K10_SPLIT={train,test} MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src:pilots/results_page_v2 \
  .venv/bin/python pilots/results_page_v2/new_claims.py [--selftest]
Writes tables/n1_order_choice_{split}.csv, n2_clustering_{split}.csv, n3_arrangement_{split}.csv
"""
from __future__ import annotations

import gc
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
PREDS = ["B1", "B2", "H1", "H2", "RCAP"]


def responses(gen, split):
    """Per-response verifier outcomes, with the same split guards as kdata._labels."""
    from mife import splits
    from mife.k10paper import kdata
    from mife.k10paper.paths import VERIF
    V = pd.read_parquet(VERIF / f"{gen}_{split}.parquet", columns=["prompt_id", "sample_index", "rule_id", "group_id", "violated"])
    if split == "train":
        assert not (set(V.group_id) & splits.test_groups())
    else:
        kdata._check_split(V.assign(split="test"), "test", gen)
    V["violated"] = V.violated.astype(np.int8)
    return V


def prompt_level(V, n=5):
    """Per prompt: k, s2X, s2sum, a_obs, a_pred, ybar, and per (prompt, sample) X for the oracle."""
    X = V.groupby(["prompt_id", "sample_index"], sort=False).violated.agg(["sum", "size"]).rename(columns={"sum": "X", "size": "k"}).reset_index()
    vr = V.groupby(["prompt_id", "rule_id"], sort=False).violated.sum().rename("v")
    V = V.join(vr, on=["prompt_id", "rule_id"])
    V["t"] = 1.0 - (V.v - V.violated) / (n - 1)
    pred = V.groupby(["prompt_id", "sample_index"], sort=False).t.prod().rename("pred")
    X = X.join(pred, on=["prompt_id", "sample_index"])
    X["obs"] = (X.X == 0).astype(float)
    s2r = (vr * (n - vr) / (n * (n - 1))).groupby(level="prompt_id").sum().rename("s2sum")
    Pp = X.groupby("prompt_id", sort=False).agg(k=("k", "first"), s2X=("X", lambda s: s.var(ddof=1)), a_obs=("obs", "mean"),
                                                a_pred=("pred", "mean"), Xsum=("X", "sum"))
    Pp = Pp.join(s2r)
    Pp["ybar"] = Pp.Xsum / (n * Pp.k)
    return Pp, X[["prompt_id", "sample_index", "X", "k"]]


def choose(df, score, value, key="set_id"):
    """Per set: value at argmin(score) (ties averaged) minus the set mean of value."""
    mn = df.groupby(key)[score].transform("min")
    pick = df[score] <= mn + 1e-12
    chosen = df[pick].groupby(key)[value].mean()
    mean = df.groupby(key)[value].mean()
    return mean - chosen  # > 0 = chosen has lower value


def n1(gen, split, P, Pp, Xs, d):
    pr = d.groupby("prompt_id")[PREDS].mean()
    M = P[["prompt_id", "group_id", "task_key", "k", "rules"]].copy()
    M = M[M.k >= 2]
    M["set_id"] = M.group_id + "|" + M.task_key.astype(str) + "|" + M.rules.map(lambda r: "+".join(sorted(r)))
    M = M.join(Pp[["ybar", "a_obs"]], on="prompt_id").join(pr, on="prompt_id")
    M = M[M.groupby("set_id").prompt_id.transform("size") >= 2].dropna(subset=["ybar"])
    S = M.drop_duplicates("set_id")[["set_id", "group_id", "task_key", "k"]].set_index("set_id")
    for p in PREDS:
        S[f"g_{p}"] = choose(M, p, "ybar")
        S[f"af_{p}"] = -choose(M, p, "a_obs")  # chosen - mean, > 0 = more all-followed
    # leave-one-response-out oracle
    Xo = Xs.merge(M[["prompt_id", "set_id"]], on="prompt_id")
    tot = Xo.groupby("prompt_id").X.transform("sum")
    Xo["loo"] = (tot - Xo.X) / (4 * Xo.k)
    Xo["yj"] = Xo.X / Xo.k
    Xo["key"] = Xo.set_id + "#" + Xo.sample_index.astype(str)
    g = choose(Xo, "loo", "yj", key="key")
    gj = pd.DataFrame({"g": g.values, "set_id": [k_.rsplit("#", 1)[0] for k_ in g.index]}).groupby("set_id").g.mean()
    S["g_oracle"] = gj
    S = S.reset_index()
    return S


def n2_table(P, Pp):
    M = P[["prompt_id", "group_id", "task_key", "k"]].merge(Pp.drop(columns="k"), left_on="prompt_id", right_index=True)
    M = M[M.k >= 2].copy()
    M["af_diff"] = M.a_obs - M.a_pred
    return M


def n3(gen, split, P, d):
    from mife.k10paper.ev.matches import load
    from encompassing import Engine, hier_weights
    c = load("position_cells")
    c = c[c.k >= 3]
    seq = P.set_index("prompt_id").rules
    c = c[c.groupby(["ctx", "slot"]).prompt_id.transform("size") >= 2]
    base = c[["ctx", "slot", "group_id", "task_key", "k", "rule_id", "type_id", "prompt_id"]]
    D = base.merge(base[["ctx", "slot", "prompt_id"]], on=["ctx", "slot"], suffixes=("_a", "_b"))
    D = D[D.prompt_id_a < D.prompt_id_b].rename(columns={"prompt_id_a": "prompt_a", "prompt_id_b": "prompt_b"}).reset_index(drop=True)
    sa, sb = D.prompt_a.map(seq).values, D.prompt_b.map(seq).values
    nb = lambda s_, sl: (s_[sl - 2] if sl >= 2 else None, s_[sl] if sl < len(s_) else None)
    D["same_nb"] = [nb(a, sl) == nb(b, sl) for a, b, sl in zip(sa, sb, D.slot.values)]
    D["pair_id"] = D.ctx + "|" + D.slot.astype(str) + "|" + D.prompt_a + ">" + D.prompt_b
    x = d.set_index(["prompt_id", "rule_id"])
    var = x.p_obs * (1 - x.p_obs) / (x.n - 1)
    ka = pd.MultiIndex.from_arrays([D.prompt_a, D.rule_id])
    kb = pd.MultiIndex.from_arrays([D.prompt_b, D.rule_id])
    D["y"] = x.p_obs.reindex(kb).values - x.p_obs.reindex(ka).values
    D["V"] = var.reindex(ka).values + var.reindex(kb).values
    for p in PREDS:
        D[f"x_{p}"] = x[p].reindex(kb).values - x[p].reindex(ka).values
    D["risk"] = (x["B2"].reindex(kb).values + x["B2"].reindex(ka).values) / 2
    assert D.y.notna().all()
    D["csq"] = D.y ** 2 - D.V
    D["w"] = hier_weights(D, "k", ["task_key", "ctx", "pair_id"])
    D["risk_decile"] = pd.qcut(D.risk, 10, labels=False, duplicates="drop")
    groups = sorted(D.group_id.unique())
    enc = []
    for name, cells in (("type", ["type_id", "k", "slot"]), ("type_risk", ["type_id", "k", "slot", "risk_decile"])):
        r = Engine(D, cells, groups).run()
        r.insert(0, "control", name)
        enc.append(r)
    return D, pd.concat(enc)


def est_rows(tabs, boot, items, gen, part):
    from mife.k10paper.ev.stats import estimate
    out = []
    for name, expr, post in items:
        r = estimate(tabs, boot, expr, with_loo=False, post=post)
        out.append(dict(generator=gen, part=part, quantity=name, k="all", est=r["est"], lo=r["lo"], hi=r["hi"]))
        rk = estimate(tabs, boot, expr, strata_mean=False, with_loo=False, post=post)
        for kk, rr in zip(next(iter(tabs.values())).index, rk):
            out.append(dict(generator=gen, part=part, quantity=name, k=kk, est=rr["est"], lo=rr["lo"], hi=rr["hi"]))
    return out


def main():
    from mife.k10paper.ev.common import GENS, data
    from mife.k10paper.ev.matches import manifest
    from mife.k10paper.ev.paths import SPLIT
    from mife.k10paper.ev.stats import Boot, group_table, macro
    P, _ = manifest()
    o1, o2, o3 = [], [], []
    for gen in GENS:
        V = responses(gen, SPLIT)
        Pp, Xs = prompt_level(V)
        del V
        gc.collect()
        d = data(gen)
        boot = Boot(sorted(d.group_id.unique()))
        # N1
        S = n1(gen, SPLIT, P, Pp, Xs, d)
        cols = [f"g_{p}" for p in PREDS] + [f"af_{p}" for p in PREDS] + ["g_oracle"]
        tabs = group_table(S, cols, ["k"], ["task_key", "set_id"])
        pp = 100.0
        items = [(f"gain_{p}_pp", (lambda m, p=p: pp * m[f"g_{p}"]), None) for p in PREDS]
        items += [(f"allfollow_gain_{p}_pp", (lambda m, p=p: pp * m[f"af_{p}"]), None) for p in PREDS]
        items += [("gain_oracle_loo_pp", lambda m: pp * m["g_oracle"], None),
                  ("gain_H2_minus_B2_pp", lambda m: pp * (m["g_H2"] - m["g_B2"]), None),
                  ("gain_A2_minus_B2_pp", lambda m: pp * (m["g_RCAP"] - m["g_B2"]), None),
                  ("share_of_oracle_H2", lambda m: m["g_H2"] / m["g_oracle"], None),
                  ("share_of_oracle_B2", lambda m: m["g_B2"] / m["g_oracle"], None)]
        o1 += est_rows(tabs, boot, items, gen, "N1")
        print(gen, "N1 done; sets:", len(S), flush=True)
        # N2
        M2 = n2_table(P, Pp)
        tabs = group_table(M2, ["s2X", "s2sum", "a_obs", "a_pred", "af_diff"], ["k"], ["task_key", "prompt_id"])
        items = [("variance_ratio", lambda m: m["s2X"] / m["s2sum"], None), ("allfollow_obs_pp", lambda m: 100 * m["a_obs"], None),
                 ("allfollow_indep_pred_pp", lambda m: 100 * m["a_pred"], None), ("allfollow_obs_minus_pred_pp", lambda m: 100 * m["af_diff"], None)]
        o2 += est_rows(tabs, boot, items, gen, "N2")
        print(gen, "N2 done", flush=True)
        del Pp, Xs, M2
        gc.collect()
        # N3
        D, enc = n3(gen, SPLIT, P, d)
        tabs = group_table(D, ["csq"], ["k"], ["task_key", "ctx", "pair_id"])
        rms = lambda r: 100 * np.sqrt(np.maximum(r, 0))
        o3 += [dict(r, part="size") for r in est_rows(tabs, boot, [("arrangement_rms_pp", lambda m: m["csq"], rms)], gen, "N3")]
        ta = group_table(D[D.same_nb], ["csq"], ["k"], ["task_key", "ctx", "pair_id"])
        tb = group_table(D[~D.same_nb], ["csq"], ["k"], ["task_key", "ctx", "pair_id"])
        f = lambda m: m["csq"]
        for nm, t in (("rms_same_neighbours_pp", ta), ("rms_changed_neighbours_pp", tb)):
            pt, bt = macro(t, boot, f, "point"), macro(t, boot, f, "boot")
            bt = bt[np.isfinite(bt)]
            o3.append(dict(generator=gen, part="adjacency", quantity=nm, k="all", est=rms(float(np.ravel(pt)[0])),
                           lo=rms(np.quantile(bt, .025)), hi=rms(np.quantile(bt, .975))))
        pa, pb = macro(ta, boot, f, "point"), macro(tb, boot, f, "point")
        ba, bb = macro(ta, boot, f, "boot"), macro(tb, boot, f, "boot")
        dd = (bb - ba).ravel()
        dd = dd[np.isfinite(dd)]
        o3.append(dict(generator=gen, part="adjacency", quantity="msq_changed_minus_same_x1e4", k="all", est=1e4 * float(np.ravel(pb)[0] - np.ravel(pa)[0]),
                       lo=1e4 * np.quantile(dd, .025), hi=1e4 * np.quantile(dd, .975)))
        o3.append(dict(generator=gen, part="counts", quantity="pairs_same_neighbours_share", k="all", est=float(D.same_nb.mean()), lo=np.nan, hi=np.nan))
        for _, r in enc.iterrows():
            o3.append(dict(generator=gen, part=f"encompassing_{r.control}", quantity=r.quantity, k="all", est=r.est, lo=r.lo, hi=r.hi))
        print(gen, "N3 done; pairs:", len(D), "same-neighbour share", round(D.same_nb.mean(), 3), flush=True)
        del D, d
        gc.collect()
    for nm, o in (("n1_order_choice", o1), ("n2_clustering", o2), ("n3_arrangement", o3)):
        T = pd.DataFrame(o)
        T["split"] = SPLIT
        T.to_csv(OUT / f"{nm}_{SPLIT}.csv", index=False)
        with pd.option_context("display.width", 220, "display.max_rows", 300):
            print(T[T.k.astype(str) == "all"].round(4).to_string(index=False))


def selftest():
    # choose(): picks the min-score row; ties averaged
    df = pd.DataFrame({"set_id": ["a"] * 3 + ["b"] * 2, "s": [3, 1, 2, 1, 1], "v": [0.5, 0.1, 0.3, 0.2, 0.4]})
    g = choose(df, "s", "v")
    assert np.isclose(g["a"], 0.3 - 0.1) and np.isclose(g["b"], 0.0)
    # prompt_level(): independence gives VR ~ 1 and obs ~ pred; a shared response shock gives VR > 1
    rng = np.random.default_rng(0)
    rows = []
    for shock in (0.0, 0.6):
        for pi in range(3000):
            p = rng.uniform(0.1, 0.5, 4)
            for j in range(5):
                bad = rng.random() < 0.3
                pj = np.clip(p + (shock if bad else -shock * 0.3 / 0.7), 0, 1)
                for r in range(4):
                    rows.append((f"s{shock}p{pi}", j, f"r{r}", "g", int(rng.random() < pj[r])))
    V = pd.DataFrame(rows, columns=["prompt_id", "sample_index", "rule_id", "group_id", "violated"])
    Pp, _ = prompt_level(V)
    for shock in ("s0.0", "s0.6"):
        x = Pp[Pp.index.str.startswith(shock)]
        print(shock, "VR", round(x.s2X.sum() / x.s2sum.sum(), 3), "allfollow obs-pred", round((x.a_obs - x.a_pred).mean(), 4))
    x0 = Pp[Pp.index.str.startswith("s0.0")]
    assert abs(x0.s2X.sum() / x0.s2sum.sum() - 1) < 0.05 and abs((x0.a_obs - x0.a_pred).mean()) < 0.01
    print("selftest ok")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
