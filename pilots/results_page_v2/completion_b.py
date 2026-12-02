"""Completion pass, part B (spec PRESPEC_completion.md, sha256 058fefef…): F2 variance split + cross-fitted 10-90%,
F4 Evaluation 1/2 multiplicity, F5 Evaluation 1 macro NLL + recalibration, F6 leave-type-out, F7 truncation.
Run order: --phase train (TRAIN analyses + recalibration fits), then --phase test; F4 runs with --phase f4.
  MIFE_K10_SPLIT={train,test} MIFE_K10_GENS=llama,gemma2b,gemma9b PYTHONPATH=src:pilots/results_page_v2 \
  .venv/bin/python pilots/results_page_v2/completion_b.py --phase {train,test,f4}
Writes tables/comp_{varsplit,eval1_extra,loto,trunc}_{split}.csv, comp_recal_coefs.json, comp_multiplicity.csv
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
PREDS = ["B1", "B2", "H1", "H2", "RCAP"]


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1); q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1); return out


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate(np.minimum(1, p[o] * (m - np.arange(m)))); out = np.empty(m); out[o] = adj; return out


def p_from_t(est, tlo, thi, df):
    tq = sst.t.ppf(0.975, df); se = (thi - tlo) / (2 * tq)
    return 2 * sst.t.sf(np.abs(est / se), df)


# ------------------------------------------------------------------ F4
def f4():
    T = ROOT / "results/k10_paper/test/tables"
    rows = []
    for f in ("position", "append", "companion", "task"):
        s = pd.read_csv(T / f"eval2_{f}_skill.csv")
        s = s[(s.stratum == "macro") & s.quantity.str.match(r"dmse_#\d$")]
        for _, r in s.iterrows():
            rows.append(dict(table="eval2", generator=r.generator, factor=f, comparison=r.quantity.replace("dmse_", ""), est=r.est,
                             t_lo=r.t_lo, t_hi=r.t_hi, p=p_from_t(r.est, r.t_lo, r.t_hi, r.t_df)))
    e1 = pd.read_csv(T / "eval1_contrasts.csv")
    for _, r in e1.iterrows():
        rows.append(dict(table="eval1", generator=r.generator, factor="nll", comparison=r.comparison, est=r.nll_reduction,
                         t_lo=r.nll_t_lo, t_hi=r.nll_t_hi, p=p_from_t(r.nll_reduction, r.nll_t_lo, r.nll_t_hi, 21)))
    R = pd.DataFrame(rows)
    R["primary"] = R.comparison.isin(["#1", "#2", "#3", "#4"])
    for tab in ("eval2", "eval1"):
        m = R.table == tab
        R.loc[m, "q_bh_table"] = bh(R.loc[m, "p"].values)
        mp = m & R.primary
        R.loc[mp, "p_holm_primary"] = holm(R.loc[mp, "p"].values)
    R.to_csv(OUT / "comp_multiplicity.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(R.round(4).to_string(index=False))
        for tab in ("eval2", "eval1"):
            x = R[R.table == tab]
            print(tab, "pointwise sig:", int(((x.t_lo > 0) | (x.t_hi < 0)).sum()), "BH sig:", int((x.q_bh_table < .05).sum()),
                  "of", len(x), "| primary Holm sig:", int((x.p_holm_primary < .05).sum()), "of", int(x.primary.sum()))


# ------------------------------------------------------------------ data helpers
def responses_full(gen, split):
    from mife import splits
    from mife.k10paper import kdata
    from mife.k10paper.paths import VERIF
    V = pd.read_parquet(VERIF / f"{gen}_{split}.parquet",
                        columns=["prompt_id", "sample_index", "rule_id", "group_id", "k", "type_id", "violated", "hit_max_tokens"])
    if split == "train":
        assert not (set(V.group_id) & splits.test_groups())
    else:
        kdata._check_split(V.assign(split="test"), "test", gen)
    return V


# ------------------------------------------------------------------ F2
def varsplit(gen, split, boot):
    import task_decomposition as td
    from mife.k10paper.ev.matches import load
    from mife.k10paper.ev.stats import estimate, group_table
    t = load("task_pairs")
    V = responses_full(gen, split)
    out = []
    def cells_from(rate_df):
        C = td.cells_from_pairs(t)
        key = pd.MultiIndex.from_arrays([C.prompt_id, C.rule_id])
        C["v"] = rate_df.v.reindex(key).values; C["n"] = rate_df.n.reindex(key).values
        C = C[C.n.notna() & (C.n > 1)].copy()
        C["p"] = C.v / C.n; C["var_p"] = C.p * (1 - C.p) / (C.n - 1)
        return C
    full = V.groupby(["prompt_id", "rule_id"]).violated.agg(v="sum", n="size")
    C = cells_from(full)
    C = C[C.k >= 3]
    agg = td.interaction_var(C, "p", "var_p")
    # main task variance: variance over the 3 tasks of the rule-averaged rate, minus its noise
    g = C.groupby(["group_id", "config_id", "task_key"]).agg(m=("p", "mean"), nv=("var_p", "sum"), J=("p", "size"), k=("k", "first")).reset_index()
    g["nv"] = g.nv / g.J ** 2
    mm = g.groupby(["group_id", "config_id"]).agg(ss=("m", "var"), noise=("nv", "mean"), I=("m", "size"), k=("k", "first")).reset_index()
    mm = mm[mm.I == 3]
    mm["mainvar"] = mm.ss - mm.noise
    A = agg.merge(mm[["group_id", "config_id", "mainvar"]], on=["group_id", "config_id"])
    tabs = group_table(A.assign(cfg=A.config_id), ["ivar", "mainvar", "tvar"], ["k"], ["cfg"])
    rms = lambda v: 100 * np.sqrt(max(v, 0))
    for q, expr in (("interaction_var", lambda m: m["ivar"]), ("main_task_var", lambda m: m["mainvar"]), ("single_rule_task_var", lambda m: m["tvar"]),
                    ("interaction_share_of_single_rule_task_var", lambda m: m["ivar"] / m["tvar"])):
        r = estimate(tabs, boot, expr, with_loo=True)
        row = dict(split=split, generator=gen, part="varsplit_k3plus", quantity=q, est=r["est"], lo=r["lo"], hi=r["hi"], t_lo=r.get("t_lo"), t_hi=r.get("t_hi"))
        if q != "interaction_share_of_single_rule_task_var":
            row.update(sd_pp=rms(r["est"]), sd_lo=rms(r["lo"]), sd_hi=rms(r["hi"]))
        out.append(row)
    # cross-fitted 10-90%: select on responses 0-1, measure on 2-4
    sel = V[V.sample_index.isin([0, 1])].groupby(["prompt_id", "rule_id"]).violated.agg(v="sum", n="size")
    mea = V[V.sample_index.isin([2, 3, 4])].groupby(["prompt_id", "rule_id"]).violated.agg(v="sum", n="size")
    Cs, Cm = cells_from(sel), cells_from(mea)
    Cs["m3"] = Cs.groupby(["group_id", "config_id", "rule_id"]).p.transform("mean")
    keep = Cs[(Cs.m3 >= 0.10) & (Cs.m3 <= 0.90)][["group_id", "config_id", "rule_id"]].drop_duplicates()
    Cm = Cm.merge(keep, on=["group_id", "config_id", "rule_id"])
    agg2 = td.interaction_var(Cm, "p", "var_p")
    tabs = group_table(agg2.assign(cfg=agg2.config_id), ["ivar", "tvar"], ["k"], ["cfg"])
    for q, col in (("interaction_var", "ivar"), ("single_rule_task_var", "tvar")):
        r = estimate(tabs, boot, lambda m, c=col: m[c], with_loo=True)
        out.append(dict(split=split, generator=gen, part="crossfit_10to90", quantity=q, est=r["est"], lo=r["lo"], hi=r["hi"],
                        t_lo=r.get("t_lo"), t_hi=r.get("t_hi"), sd_pp=rms(r["est"]), sd_lo=rms(r["lo"]), sd_hi=rms(r["hi"])))
    return out


# ------------------------------------------------------------------ F5
def platt_fit(p, v, n):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    X = np.c_[np.ones_like(z), z]; b = np.array([0.0, 1.0])
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(X @ b)))
        g = X.T @ (v - n * mu); H = (X * (n * mu * (1 - mu))[:, None]).T @ X
        step = np.linalg.solve(H, g); b = b + step
        if np.abs(step).max() < 1e-9:
            break
    return b.tolist()


def platt_apply(p, b):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return 1 / (1 + np.exp(-(b[0] + b[1] * z)))


def eval1_extra(gen, split, d, boot, coefs):
    from mife.k10paper.ev.common import COMPS
    from mife.k10paper.ev.eval1 import S1
    gix = {g: i for i, g in enumerate(boot.groups)}; G = boot.G
    gi = d.group_id.map(gix).values; v, n = d.v.values.astype(float), d.n.values.astype(float)
    out = []
    types = sorted(d.type_id.unique())
    # macro NLL reduction (equal weight per type)
    tst = {t: {p: S1(d[p].values[m], v[m], n[m], gi[m], G) for p in PREDS} for t in types for m in [(d.type_id == t).values]}
    for cid, c, k, _, prim in COMPS[:4]:
        f = lambda W: np.nanmean(np.vstack([tst[t][c].m(W)["nll"] - tst[t][k].m(W)["nll"] for t in types]), axis=0)
        pt, bt = f(boot.one)[0], f(boot.M)
        bt = bt[np.isfinite(bt)]
        out.append(dict(split=split, generator=gen, quantity=f"macro_nll_reduction_{cid}", est=pt, lo=np.quantile(bt, .025), hi=np.quantile(bt, .975)))
    if coefs is not None:
        st = {p: S1(platt_apply(d[p].values, coefs[gen][p]), v, n, gi, G) for p in PREDS}
        for cid, c, k, _, prim in COMPS[:4]:
            f = lambda W: st[c].m(W)["nll"] - st[k].m(W)["nll"]
            pt, bt = f(boot.one)[0], f(boot.M)
            out.append(dict(split=split, generator=gen, quantity=f"recalibrated_nll_reduction_{cid}", est=pt, lo=np.quantile(bt, .025), hi=np.quantile(bt, .975)))
    return out


# ------------------------------------------------------------------ F6
def loto(gen, split, boot):
    from mife.k10paper.ev.position2 import cells, contrasts
    from mife.k10paper.ev.sigtests import boot_macro, pool_matrix
    _, C, _ = contrasts(cells(gen))
    pts, bts = {}, {}
    for t, sub in C.groupby("type_id"):
        tab = pool_matrix(sub, "last_mid", ["k"], ["task_key", "ctx"], boot.groups)
        pts[t], bts[t] = boot_macro(tab, boot)
    order = sorted(pts, key=lambda t: -pts[t])
    out = []
    for drop in (0, 1, 2):
        keep = order[drop:]
        pt = np.mean([pts[t] for t in keep]); bt = np.nanmean(np.vstack([bts[t] for t in keep]), axis=0)
        out.append(dict(split=split, generator=gen, quantity=f"equal_type_last_minus_middle_drop_top{drop}", dropped=";".join(order[:drop]),
                        est_pp=100 * pt, lo=100 * np.quantile(bt, .025), hi=100 * np.quantile(bt, .975)))
    return out


# ------------------------------------------------------------------ F7
def trunc(gen, split, boot):
    from mife.k10paper.ev.matches import load
    from mife.k10paper.ev.position2 import contrasts
    from mife.k10paper.ev.sigtests import boot_macro, pool_matrix
    V = responses_full(gen, split)
    out = [dict(split=split, generator=gen, quantity="share_truncated_responses_pct", version="-", est=100 * V.hit_max_tokens.mean())]
    for version, Vx in (("all", V), ("truncated_excluded", V[~V.hit_max_tokens.astype(bool)])):
        r = Vx.groupby(["prompt_id", "rule_id", "group_id", "k", "type_id"]).violated.mean().rename("p").reset_index()
        bk = r.groupby(["k", "group_id"]).p.mean().groupby("k").mean()
        for kk, val in bk.items():
            out.append(dict(split=split, generator=gen, quantity=f"violation_rate_k{kk}_pct", version=version, est=100 * val))
        lt = r[r.type_id.str.startswith("length_constraints") & r.k.isin([1, 10])]
        rr = lt.groupby(["group_id", "rule_id", "type_id", "k"]).p.mean().unstack("k").dropna()
        rr["diff"] = rr[10] - rr[1]
        for t, s in rr.reset_index().groupby("type_id"):
            out.append(dict(split=split, generator=gen, quantity=f"k10_minus_k1_{t.split(':')[1]}_pp", version=version, est=100 * s.groupby("group_id")["diff"].mean().mean()))
        c = load("position_cells")
        c = c.merge(r[["prompt_id", "rule_id", "p"]], on=["prompt_id", "rule_id"], how="inner")
        _, C, _ = contrasts(c)
        tab = pool_matrix(C, "last_mid", ["k"], ["task_key", "ctx"], boot.groups)
        pt, bt = boot_macro(tab, boot)
        out.append(dict(split=split, generator=gen, quantity="last_minus_middle_pp", version=version, est=100 * pt,
                        lo=100 * np.nanquantile(bt, .025), hi=100 * np.nanquantile(bt, .975)))
    return out


def main(phase):
    if phase == "f4":
        return f4()
    from mife.k10paper.ev.common import GENS, data
    from mife.k10paper.ev.paths import SPLIT
    from mife.k10paper.ev.stats import Boot
    assert SPLIT == phase
    coef_path = OUT / "comp_recal_coefs.json"
    coefs = json.loads(coef_path.read_text()) if phase == "test" else {}
    VS, E1, LO, TR = [], [], [], []
    for gen in GENS:
        d = data(gen)
        boot = Boot(sorted(d.group_id.unique()))
        if phase == "train":
            coefs[gen] = {p: platt_fit(d[p].values, d.v.values.astype(float), d.n.values.astype(float)) for p in PREDS}
        E1 += eval1_extra(gen, SPLIT, d, boot, coefs if phase == "test" else None)
        del d; gc.collect()
        VS += varsplit(gen, SPLIT, boot); gc.collect()
        LO += loto(gen, SPLIT, boot); gc.collect()
        TR += trunc(gen, SPLIT, boot); gc.collect()
        print(gen, "done", flush=True)
    if phase == "train":
        coef_path.write_text(json.dumps(coefs, indent=1))
    for nm, o in (("varsplit", VS), ("eval1_extra", E1), ("loto", LO), ("trunc", TR)):
        T = pd.DataFrame(o); T.to_csv(OUT / f"comp_{nm}_{SPLIT}.csv", index=False)
        with pd.option_context("display.width", 220, "display.max_rows", 200):
            print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        rng = np.random.default_rng(0); p = rng.uniform(.05, .6, 20000); truep = 1 / (1 + np.exp(-(0.3 + 1.5 * np.log(p / (1 - p)))))
        n = np.full(20000, 5.0); v = rng.binomial(5, truep).astype(float)
        b = platt_fit(p, v, n); print("platt", np.round(b, 2)); assert abs(b[0] - .3) < .1 and abs(b[1] - 1.5) < .1
        print("bh/holm", bh([.01, .02, .03, .5]).round(3), holm([.01, .02, .03, .5]).round(3)); print("selftest ok")
    else:
        main(sys.argv[sys.argv.index("--phase") + 1])
