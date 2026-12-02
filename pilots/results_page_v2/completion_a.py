"""Completion pass, part A (spec PRESPEC_completion.md, sha256 058fefef…): F1 noise-corrected error cuts for every
"where" row (+ subset differences on TEST and TRAIN), F2 interaction rows with k >= 3, F3 per-type sizes with
jackknife-t + BH. Run: MIFE_K10_SPLIT={train,test} MIFE_K10_GENS=llama,gemma2b,gemma9b \
  PYTHONPATH=src:pilots/results_page_v2 .venv/bin/python pilots/results_page_v2/completion_a.py [--selftest]
Writes tables/comp_errorcut_{split}.csv, comp_errorcut_diff_{split}.csv, comp_sizes_{split}.csv
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
sys.path.insert(0, str(HERE))
B, SEED = 10_000, 20261203


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out


def boot_M(groups):
    rng = np.random.default_rng(SEED)
    G = len(groups)
    idx = rng.integers(0, G, size=(B, G))
    M = np.zeros((B, G))
    np.add.at(M, (np.repeat(np.arange(B), G), idx.ravel()), 1.0)
    return M


def pool_sums(D, groups):
    """Per-pool weighted sums for the error-cut ratio: dmse (B - H), mse_B, V."""
    eB, eH = (D.x_B2 - D.y) ** 2, (D.x_H2 - D.y) ** 2
    S = pd.DataFrame({"g": D.group_id.values, "d": D.w * (eB - eH), "b": D.w * eB, "v": D.w * D.V, "w": D.w}).groupby("g").sum()
    return S.reindex(groups).fillna(0.0).to_numpy()


def ratios(S, M):
    """S: (G, 4) sums; M: (R, G). Returns raw % and noise-corrected % arrays (R,)."""
    T = M @ S
    d, b, v = T[:, 0], T[:, 1], T[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * d / b, 100 * d / (b - v)


def summ(pt, bt):
    bt = bt[np.isfinite(bt)]
    return float(pt), float(np.quantile(bt, .025)), float(np.quantile(bt, .975))


def rows_for(factor, D, subsets, groups, M, gen, split):
    one = np.ones((1, len(groups)))
    out, sums = [], {}
    for name, mask in subsets.items():
        S = pool_sums(D[mask], groups)
        sums[name] = S
        (pr, pn), (br, bn) = ratios(S, one), ratios(S, M)
        er, lr, hr = summ(pr[0], br)
        en, ln, hn = summ(pn[0], bn)
        out.append(dict(split=split, generator=gen, factor=factor, subset=name, raw_pct=er, raw_lo=lr, raw_hi=hr,
                        nc_pct=en, nc_lo=ln, nc_hi=hn, n_rows=int(mask.sum())))
    return out, sums


def diff_row(factor, a, b, sums, M, gen, split, groups):
    one = np.ones((1, len(groups)))
    pa, pb = ratios(sums[a], one)[1], ratios(sums[b], one)[1]
    ba, bb = ratios(sums[a], M)[1], ratios(sums[b], M)[1]
    e, lo, hi = summ((pa - pb)[0], ba - bb)
    ra, rb = ratios(sums[a], one)[0], ratios(sums[b], one)[0]
    rba, rbb = ratios(sums[a], M)[0], ratios(sums[b], M)[0]
    er, lr, hr = summ((ra - rb)[0], rba - rbb)
    return dict(split=split, generator=gen, factor=factor, contrast=f"{a}_minus_{b}", nc_diff=e, nc_lo=lo, nc_hi=hi,
                raw_diff=er, raw_lo=lr, raw_hi=hr)


def build(gen, split):
    from encompassing import hier_weights
    from mife.k10paper.ev.common import PREDS, data
    from mife.k10paper.ev.matches import load
    d = data(gen)
    x = d.set_index(["prompt_id", "rule_id"])
    var = x.p_obs * (1 - x.p_obs) / (x.n - 1)

    def two(df, pa, pb):
        ka = pd.MultiIndex.from_arrays([df[pa], df.rule_id]); kb = pd.MultiIndex.from_arrays([df[pb], df.rule_id])
        df = df.copy()
        df["y"] = x.p_obs.reindex(kb).values - x.p_obs.reindex(ka).values
        df["V"] = var.reindex(ka).values + var.reindex(kb).values
        for p in ("B2", "H2"):
            df[f"x_{p}"] = x[p].reindex(kb).values - x[p].reindex(ka).values
        assert df.y.notna().all()
        return df
    F = {}
    # position, ordering-averaged slot pairs, k >= 3
    cc = load("position_cells")
    key = pd.MultiIndex.from_arrays([cc.prompt_id, cc.rule_id])
    cc = cc.assign(p=cc.a * x.p_obs.reindex(key).values, a2v=cc.a ** 2 * var.reindex(key).values,
                   qB2=cc.a * x["B2"].reindex(key).values, qH2=cc.a * x["H2"].reindex(key).values)
    C = cc.groupby(["ctx", "slot"])[["p", "a2v", "qB2", "qH2"]].sum()
    P = load("position_pairs")
    P = P[P.k >= 3].copy()
    ci = C.reindex(pd.MultiIndex.from_arrays([P.ctx, P.i])); cj = C.reindex(pd.MultiIndex.from_arrays([P.ctx, P.j]))
    P["y"] = cj.p.values - ci.p.values; P["V"] = cj.a2v.values + ci.a2v.values
    P["x_B2"] = cj.qB2.values - ci.qB2.values; P["x_H2"] = cj.qH2.values - ci.qH2.values
    P["w"] = hier_weights(P, "k", ["task_key", "ctx", "pair_id"])
    last = (P.i == P.k) | (P.j == P.k)
    F["position"] = (P, {"all": np.ones(len(P), bool), "with_last_slot": last.values, "without_last_slot": (~last).values})
    del cc, C
    # matched pairs (k = 3..7)
    import matched_position as MP
    MPP, _ = MP.build_pairs()
    MPP = two(MPP[MPP.k >= 3], "prompt_a", "prompt_b")
    MPP["w"] = hier_weights(MPP, "k", ["task_key", "ctx", "pair_id"])
    F["position_matched"] = (MPP, {"all": np.ones(len(MPP), bool)})
    # append, every retained rule; former last = slot == k_before
    A = two(load("append"), "prompt_before", "prompt_after")
    A["w"] = hier_weights(A, "transition", ["task_key", "pair_id"])
    fl = (A.slot == A.k_before).values
    early = A.k_before.between(2, 5).values; late = A.k_before.between(5, 8).values
    F["append"] = (A, {"other_rules": ~fl, "former_last": fl, "other_early": ~fl & early, "other_late": ~fl & late})
    # companion
    Cp = two(load("companion_pairs"), "prompt_a", "prompt_b")
    Cp["w"] = hier_weights(Cp, "k", ["task_key", "ctx", "cmp_id"])
    F["companion"] = (Cp, None)
    # task
    Tk = two(load("task_pairs"), "prompt_a", "prompt_b")
    Tk["cfg_target"] = Tk.config_id + "|" + Tk.rule_id
    Tk["w"] = hier_weights(Tk, "k", ["cfg_target", "cmp_id"])
    F["task"] = (Tk, None)
    # task x rule interaction, k >= 3 (D4)
    import task_decomposition as td
    t = load("task_pairs")
    Ce = td.cells_from_pairs(t)
    k_ = pd.MultiIndex.from_arrays([Ce.prompt_id, Ce.rule_id])
    R = Ce[["group_id", "config_id", "task_key", "rule_id", "k", "prompt_id"]].copy()
    R["po"] = x.p_obs.reindex(k_).values; R["vv"] = var.reindex(k_).values
    for p in ("B2", "H2"):
        R[f"q_{p}"] = x[p].reindex(k_).values
    R = R.dropna()
    R = R[(R.groupby(["group_id", "config_id"]).task_key.transform("nunique") == 3) & (R.k >= 3)].copy()
    R["y"] = td.double_center(R, "po")
    for p in ("B2", "H2"):
        R[f"x_{p}"] = td.double_center(R, f"q_{p}")
    J = R.groupby(["group_id", "config_id"]).rule_id.transform("nunique")
    R["V"] = (1 - 1 / 3) * (1 - 1 / J) * R.vv
    R["cell"] = R.task_key.astype(str) + "|" + R.rule_id.astype(str)
    R["w"] = hier_weights(R, "k", ["config_id", "cell"])
    F["task_interaction_k3plus"] = (R, {"all": np.ones(len(R), bool)})
    return d, F


def strong_flags(gen, split, Cp):
    """TEST: TRAIN-chosen strong pairs. TRAIN: cross-fitted (chosen on the other 4 folds)."""
    from mife.k10paper import kdata
    if split == "test":
        S = pd.read_csv(HERE / "tables_full" / "companion_strong_pairs_train.csv")
        sset = set(zip(S[S.generator == gen].target_type, S[S.generator == gen].companion_type))
        return np.array([(t, a) in sset or (t, b) in sset for t, a, b in zip(Cp.type_id, Cp.comp_a_type, Cp.comp_b_type)])
    import companion_decomposition as cd
    from mife.k10paper.ev.stats import Boot
    FOG = kdata.fold_of_group()
    L = kdata.labels_prompt_rule(gen, split)
    h = cd.load_ctx(gen, split, L.set_index(["prompt_id", "rule_id"])[["v", "n"]])
    sets = {}
    for f in sorted(set(FOG.values())):
        hf = h[h.group_id.map(FOG) != f]
        P = cd.pair_table(hf, Boot(sorted(hf.group_id.unique())), gen, split)
        sets[f] = set(zip(P[P.q_bh < 0.05].target_type, P[P.q_bh < 0.05].companion_type))
    fold = Cp.group_id.map(FOG).values
    return np.array([(t, a) in sets[f] or (t, b) in sets[f] for t, a, b, f in zip(Cp.type_id, Cp.comp_a_type, Cp.comp_b_type, fold)])


def high_flags(gen, split, Tk):
    from mife.k10paper import kdata
    if split == "test":
        S = pd.read_csv(HERE / "tables_full" / "task_sensitivity_split_train.csv")
        hs = set(S[(S.generator == gen) & (S.group == "high")].type_id)
        return Tk.type_id.isin(hs).values
    import crossfit_splits as cf
    from mife.k10paper.ev.matches import load
    FOG = kdata.fold_of_group()
    t = load("task_pairs")
    lab = kdata.labels_prompt_rule(gen, split).set_index(["prompt_id", "rule_id"])[["v", "n"]]
    sets = {f: cf.task_excess(t[t.group_id.map(FOG) != f], lab, gen) for f in sorted(set(FOG.values()))}
    fold = Tk.group_id.map(FOG).values
    return np.array([ty in sets[f] for ty, f in zip(Tk.type_id, fold)])


def sizes(gen, split, d):
    """F3: per-type noise-corrected mean square with jackknife-t, for position (order-corrected V), companion, task."""
    from mife.k10paper.ev import eval2
    from mife.k10paper.ev import position_rms_ordercorr as po
    from mife.k10paper.ev.stats import Boot, estimate, group_table
    from mife.k10paper.ev.matches import load
    out = []
    P = po.pairs_with_V(po.cells(gen))
    boot = Boot(sorted(P.group_id.unique()))
    x, var = eval2._rates(d)
    cp = load("companion_pairs")
    ka = pd.MultiIndex.from_arrays([cp.prompt_a, cp.rule_id]); kb = pd.MultiIndex.from_arrays([cp.prompt_b, cp.rule_id])
    cp["csq"] = (x.p_obs.reindex(kb).values - x.p_obs.reindex(ka).values) ** 2 - var.reindex(ka).values - var.reindex(kb).values
    tk = load("task_pairs")
    ka = pd.MultiIndex.from_arrays([tk.prompt_a, tk.rule_id]); kb = pd.MultiIndex.from_arrays([tk.prompt_b, tk.rule_id])
    tk["csq"] = (x.p_obs.reindex(kb).values - x.p_obs.reindex(ka).values) ** 2 - var.reindex(ka).values - var.reindex(kb).values
    tk["cfg"] = tk.config_id
    for factor, D, lv in (("position", P, ["task_key", "ctx", "pair_id"]), ("companion", cp, ["task_key", "ctx", "cmp_id"]),
                          ("task", tk, ["cfg", "cmp_id"])):
        for t, sub in D.groupby("type_id"):
            tabs = group_table(sub, ["csq"], ["k"], lv)
            r = estimate(tabs, boot, lambda m: m["csq"], with_loo=True)
            tq = sst.t.ppf(0.975, r["t_df"])
            se = (r["t_hi"] - r["est"]) / tq
            p1 = float(sst.t.sf(r["est"] / se, r["t_df"])) if se > 0 else (0.0 if r["est"] > 0 else 1.0)
            rms = lambda v: 100 * np.sqrt(max(v, 0.0))
            out.append(dict(split=split, generator=gen, factor=factor, type_id=t, rms_pp=rms(r["est"]), rms_lo_t=rms(r["t_lo"]),
                            rms_hi_t=rms(r["t_hi"]), rms_lo_boot=rms(r["lo"]), rms_hi_boot=rms(r["hi"]), p_one_sided=p1,
                            n_pools=r.get("n_groups", np.nan), t_df=r["t_df"]))
    return out


def main():
    from mife.k10paper.ev.common import GENS
    from mife.k10paper.ev.paths import SPLIT
    E, Dd, Sz = [], [], []
    for gen in GENS:
        d, F = build(gen, SPLIT)
        groups = sorted(d.group_id.unique())
        M = boot_M(groups)
        Cp = F["companion"][0]
        st = strong_flags(gen, SPLIT, Cp)
        F["companion"] = (Cp, {"all": np.ones(len(Cp), bool), "strong": st, "weak": ~st})
        Tk = F["task"][0]
        hi = high_flags(gen, SPLIT, Tk)
        F["task"] = (Tk, {"all": np.ones(len(Tk), bool), "high": hi, "low": ~hi})
        for factor, (D, subs) in F.items():
            rows, sums = rows_for(factor, D, subs, groups, M, gen, SPLIT)
            E += rows
            if factor == "companion":
                Dd.append(diff_row(factor, "strong", "weak", sums, M, gen, SPLIT, groups))
            if factor == "task":
                Dd.append(diff_row(factor, "high", "low", sums, M, gen, SPLIT, groups))
            if factor == "position":
                Dd.append(diff_row(factor, "with_last_slot", "without_last_slot", sums, M, gen, SPLIT, groups))
            if factor == "append":
                Dd.append(diff_row(factor, "other_early", "other_late", sums, M, gen, SPLIT, groups))
        print(gen, "F1/F2 done", flush=True)
        del F, Cp, Tk
        gc.collect()
        Sz += sizes(gen, SPLIT, d)
        print(gen, "F3 done", flush=True)
        del d
        gc.collect()
    E, Dd, Sz = pd.DataFrame(E), pd.DataFrame(Dd), pd.DataFrame(Sz)
    Sz["q_bh"] = np.nan
    for f in Sz.factor.unique():
        m = Sz.factor == f
        Sz.loc[m, "q_bh"] = bh(Sz.loc[m, "p_one_sided"].values)
    E.to_csv(OUT / f"comp_errorcut_{SPLIT}.csv", index=False)
    Dd.to_csv(OUT / f"comp_errorcut_diff_{SPLIT}.csv", index=False)
    Sz.to_csv(OUT / f"comp_sizes_{SPLIT}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 300):
        print(E.round(2).to_string(index=False)); print(Dd.round(2).to_string(index=False))
        print(Sz.groupby(["factor", "generator"]).apply(lambda x: (x.q_bh < .05).sum()))


def selftest():
    # noise-corrected cut: probe = truth, baseline = 0; y = truth + noise -> nc cut = 100%, raw < 100%
    rng = np.random.default_rng(0)
    n, G = 400000, 10
    truth = rng.normal(0, .05, n); noise = rng.normal(0, .1, n)
    D = pd.DataFrame({"group_id": rng.integers(0, G, n).astype(str), "y": truth + noise, "x_B2": 0.0, "x_H2": truth, "V": .01, "w": 1.0})
    S = pool_sums(D, sorted(D.group_id.unique()))
    raw, nc = ratios(S, np.ones((1, G)))
    print("raw %.1f%%  noise-corrected %.1f%%" % (raw[0], nc[0]))
    assert abs(nc[0] - 100) < 5 and raw[0] < 30
    print("selftest ok")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
